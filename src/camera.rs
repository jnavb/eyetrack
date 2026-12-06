//! Native macOS camera capture through AVFoundation.
//!
//! The camera (MX Brio: MJPEG/NV12 over USB) is decoded by AVFoundation and handed to us as
//! 32BGRA. The capture callback copies the newest frame into a single slot; older frames that
//! the consumer did not pick up are dropped, so latency never builds up.

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_av_foundation::{
    AVCaptureConnection, AVCaptureDevice, AVCaptureDeviceFormat, AVCaptureDeviceInput,
    AVCaptureOutput, AVCaptureSession, AVCaptureVideoDataOutput,
    AVCaptureVideoDataOutputSampleBufferDelegate, AVMediaTypeVideo,
};
use objc2_core_media::{
    CMFormatDescription, CMSampleBuffer, CMVideoFormatDescriptionGetDimensions,
};
use objc2_core_video::{
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight,
    CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
    CVPixelBufferUnlockBaseAddress, kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_32BGRA,
};
use objc2_foundation::{NSDictionary, NSNumber, NSObject, NSObjectProtocol, NSString};

/// A tightly packed BGRA frame (stride = width * 4).
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
    /// When the capture callback received the frame.
    pub captured: Instant,
    /// Monotonic frame counter, counts every delivered frame (including dropped ones).
    pub seq: u64,
}

#[derive(Default)]
struct SlotState {
    latest: Option<Frame>,
    spare: Vec<Vec<u8>>,
    seq: u64,
}

#[derive(Default)]
struct Slot {
    state: Mutex<SlotState>,
    ready: Condvar,
}

impl Slot {
    fn push(&self, width: usize, height: usize, src: *const u8, stride: usize) {
        let row = width * 4;
        let mut st = self.state.lock().unwrap();
        let mut buf = st.spare.pop().unwrap_or_default();
        buf.resize(row * height, 0);
        // SAFETY: src points at a locked CVPixelBuffer of `height` rows of `stride` bytes.
        unsafe {
            if stride == row {
                std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), row * height);
            } else {
                for y in 0..height {
                    std::ptr::copy_nonoverlapping(
                        src.add(y * stride),
                        buf.as_mut_ptr().add(y * row),
                        row,
                    );
                }
            }
        }
        st.seq += 1;
        let frame = Frame {
            width,
            height,
            data: buf,
            captured: Instant::now(),
            seq: st.seq,
        };
        if let Some(old) = st.latest.replace(frame) {
            st.spare.push(old.data);
        }
        drop(st);
        self.ready.notify_one();
    }
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "EyetrackFrameDelegate"]
    #[ivars = Arc<Slot>]
    struct FrameDelegate;

    unsafe impl NSObjectProtocol for FrameDelegate {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for FrameDelegate {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        fn did_output(&self, _output: &AVCaptureOutput, sample: &CMSampleBuffer, _conn: &AVCaptureConnection) {
            let Some(pb) = (unsafe { sample.image_buffer() }) else { return };
            unsafe {
                if CVPixelBufferLockBaseAddress(&pb, CVPixelBufferLockFlags::ReadOnly) != 0 {
                    return;
                }
                let base = CVPixelBufferGetBaseAddress(&pb) as *const u8;
                if !base.is_null() {
                    self.ivars().push(
                        CVPixelBufferGetWidth(&pb),
                        CVPixelBufferGetHeight(&pb),
                        base,
                        CVPixelBufferGetBytesPerRow(&pb),
                    );
                }
                CVPixelBufferUnlockBaseAddress(&pb, CVPixelBufferLockFlags::ReadOnly);
            }
        }
    }
);

impl FrameDelegate {
    fn new(slot: Arc<Slot>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(slot);
        unsafe { msg_send![super(this), init] }
    }
}

pub struct Camera {
    session: Retained<AVCaptureSession>,
    _output: Retained<AVCaptureVideoDataOutput>,
    _delegate: Retained<FrameDelegate>,
    _queue: dispatch2::DispatchRetained<DispatchQueue>,
    slot: Arc<Slot>,
    last_seq: u64,
    pub name: String,
    pub format: String,
}

fn video_devices() -> Vec<Retained<AVCaptureDevice>> {
    #[allow(deprecated)]
    let devices = unsafe { AVCaptureDevice::devicesWithMediaType(AVMediaTypeVideo.unwrap()) };
    devices.to_vec()
}

fn format_info(f: &AVCaptureDeviceFormat) -> (i32, i32, f64, String) {
    unsafe {
        let desc: Retained<CMFormatDescription> = f.formatDescription();
        let dims = CMVideoFormatDescriptionGetDimensions(&desc);
        let sub = desc.media_sub_type().to_be_bytes();
        let fourcc: String = sub
            .iter()
            .map(|&b: &u8| if b.is_ascii_graphic() { b as char } else { '?' })
            .collect();
        let max_fps = f
            .videoSupportedFrameRateRanges()
            .iter()
            .map(|r| r.maxFrameRate())
            .fold(0.0, f64::max);
        (dims.width, dims.height, max_fps, fourcc)
    }
}

/// Print every camera and the formats it offers.
/// The camera to use: `auto` picks a Logitech MX Brio if connected, else the Mac's built-in
/// FaceTime camera (never an iPhone's Continuity Camera unless asked for by name); any other
/// value is matched against camera names.
pub fn resolve(filter: &str) -> Result<String> {
    let names: Vec<String> = video_devices()
        .iter()
        .map(|d| unsafe { d.localizedName() }.to_string())
        .collect();
    let find = |needle: &str| {
        names
            .iter()
            .find(|n| n.to_lowercase().contains(&needle.to_lowercase()))
            .cloned()
    };
    let found = if filter == "auto" {
        find("mx brio").or_else(|| find("facetime"))
    } else {
        find(filter)
    };
    found.ok_or_else(|| anyhow!("no camera matching {filter:?}; cameras: {names:?}"))
}

/// Diagonal field of view (degrees) assumed for a camera before it has a calibration. The MX
/// Brio's widest setting is 90°; MacBook FaceTime cameras are narrower (Apple publishes no
/// figure: calibration absorbs the remaining error).
pub fn default_fov(name: &str) -> f64 {
    if name.to_lowercase().contains("facetime") {
        78.0
    } else {
        90.0
    }
}

pub fn list() {
    for d in video_devices() {
        let name = unsafe { d.localizedName() };
        println!("{name}");
        for f in unsafe { d.formats() }.iter() {
            let (w, h, fps, cc) = format_info(&f);
            println!("    {w}x{h} @ {fps:.0} fps  {cc}");
        }
    }
}

impl Camera {
    /// Open the first camera whose name contains `name_filter` (case-insensitive) at the given
    /// resolution and frame rate.
    pub fn open(name_filter: &str, width: i32, height: i32, fps: f64) -> Result<Camera> {
        let needle = name_filter.to_lowercase();
        let device = video_devices()
            .into_iter()
            .find(|d| {
                unsafe { d.localizedName() }
                    .to_string()
                    .to_lowercase()
                    .contains(&needle)
            })
            .ok_or_else(|| anyhow!("no camera matching {name_filter:?} (run with --list)"))?;
        let name = unsafe { device.localizedName() }.to_string();

        let format = unsafe { device.formats() }
            .iter()
            .filter(|f| {
                let (w, h, _, _) = format_info(f);
                w == width && h == height
            })
            // Highest frame rate; on a tie prefer NV12 ('420v'), the camera's native layout.
            .max_by(|a, b| {
                let (fa, fb) = (format_info(a), format_info(b));
                fa.2.total_cmp(&fb.2)
                    .then((fa.3 == "420v").cmp(&(fb.3 == "420v")))
            })
            .ok_or_else(|| anyhow!("{name} has no {width}x{height} format (run with --list)"))?;
        let (_, _, max_fps, fourcc) = format_info(&format);
        let fps = fps.min(max_fps);

        unsafe {
            let session = AVCaptureSession::new();
            session.beginConfiguration();

            let input = AVCaptureDeviceInput::deviceInputWithDevice_error(&device)
                .map_err(|e| anyhow!("cannot open {name}: {}", e.localizedDescription()))?;
            if !session.canAddInput(&input) {
                bail!("session refused input {name}");
            }
            session.addInput(&input);

            let output = AVCaptureVideoDataOutput::new();
            output.setAlwaysDiscardsLateVideoFrames(true);
            let key: &NSString =
                &*(kCVPixelBufferPixelFormatTypeKey as *const _ as *const NSString);
            let value = NSNumber::new_u32(kCVPixelFormatType_32BGRA);
            let settings: Retained<NSDictionary<NSString, AnyObject>> =
                NSDictionary::from_slices(&[key], &[value.as_ref() as &AnyObject]);
            output.setVideoSettings(Some(&settings));

            let slot = Arc::new(Slot::default());
            let delegate = FrameDelegate::new(slot.clone());
            let queue = DispatchQueue::new("eyetrack.camera", None);
            output.setSampleBufferDelegate_queue(
                Some(ProtocolObject::from_ref(&*delegate)),
                Some(&queue),
            );
            if !session.canAddOutput(&output) {
                bail!("session refused video output");
            }
            session.addOutput(&output);

            device
                .lockForConfiguration()
                .map_err(|e| anyhow!("cannot configure {name}: {}", e.localizedDescription()))?;
            // Use the camera's own frame duration for the closest supported rate: an arbitrary
            // CMTime that is not exactly a supported duration raises an exception.
            let range = format
                .videoSupportedFrameRateRanges()
                .iter()
                .min_by(|a, b| {
                    (a.maxFrameRate() - fps)
                        .abs()
                        .total_cmp(&(b.maxFrameRate() - fps).abs())
                })
                .ok_or_else(|| anyhow!("{name}: format has no frame rates"))?;
            let configured = objc2::exception::catch(AssertUnwindSafe(|| {
                device.setActiveFormat(&format);
                device.setActiveVideoMinFrameDuration(range.minFrameDuration());
                device.setActiveVideoMaxFrameDuration(range.minFrameDuration());
            }));
            device.unlockForConfiguration();
            if let Err(e) = configured {
                bail!("{name} rejected {width}x{height} @ {fps} fps: {e:?}");
            }
            let fps = range.maxFrameRate();

            session.commitConfiguration();
            session.startRunning();

            Ok::<_, anyhow::Error>(Camera {
                session,
                _output: output,
                _delegate: delegate,
                _queue: queue,
                slot,
                last_seq: 0,
                name,
                format: format!("{width}x{height} @ {fps:.0} fps ({fourcc})"),
            })
        }
        .context("starting capture")
    }

    /// Wait for a frame newer than the last one returned. Returns `None` on timeout.
    /// `dropped` is set to how many frames were skipped since the previous call.
    pub fn next(&mut self, timeout: Duration) -> Option<(Frame, u64)> {
        let st = self.slot.state.lock().unwrap();
        let (mut st, _) = self
            .slot
            .ready
            .wait_timeout_while(st, timeout, |s| s.latest.is_none())
            .unwrap();
        let frame = st.latest.take()?;
        let dropped = frame.seq.saturating_sub(self.last_seq + 1);
        self.last_seq = frame.seq;
        Some((frame, dropped))
    }

    /// Give a frame buffer back so the capture thread can reuse it.
    pub fn recycle(&self, frame: Frame) {
        let mut st = self.slot.state.lock().unwrap();
        if st.spare.len() < 3 {
            st.spare.push(frame.data);
        }
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        unsafe { self.session.stopRunning() };
    }
}
