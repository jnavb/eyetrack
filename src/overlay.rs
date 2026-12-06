//! A click-through frame drawn over the screen to show which pane the gaze selects. A borderless,
//! transparent window above normal windows, on every Space (also over full-screen apps), that
//! never takes focus or mouse events.

use std::time::Duration;

use objc2::MainThreadMarker;
use objc2::rc::Retained;
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSBackingStoreType, NSBox, NSBoxType, NSColor,
    NSEventMask, NSStatusWindowLevel, NSTitlePosition, NSWindow, NSWindowCollectionBehavior,
    NSWindowStyleMask,
};
use objc2_foundation::{NSDate, NSDefaultRunLoopMode, NSPoint, NSRect, NSSize};

pub struct Overlay {
    app: Retained<NSApplication>,
    window: Retained<NSWindow>,
    frame: Retained<NSBox>,
    /// Main display height in points (AppKit's y axis points up from the bottom).
    screen_h: f64,
    shown: Option<[f64; 4]>,
}

/// Highlight colour: a soft cyan, visible on dark and light terminals.
const RGBA: [f64; 4] = [0.30, 0.80, 1.00, 0.85];
const BORDER_PT: f64 = 3.0;

impl Overlay {
    pub fn new(mtm: MainThreadMarker, screen_h: f64) -> Overlay {
        let app = NSApplication::sharedApplication(mtm);
        // An accessory app: no Dock icon, never becomes the active app.
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
        app.finishLaunching();
        let rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(10.0, 10.0));
        // SAFETY: standard window creation on the main thread.
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                mtm.alloc(),
                rect,
                NSWindowStyleMask::Borderless,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        // SAFETY: the window is owned by `Retained`, not released on close.
        unsafe { window.setReleasedWhenClosed(false) };
        window.setOpaque(false);
        window.setHasShadow(false);
        window.setBackgroundColor(Some(&NSColor::clearColor()));
        window.setIgnoresMouseEvents(true);
        window.setLevel(NSStatusWindowLevel);
        window.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::Stationary
                | NSWindowCollectionBehavior::IgnoresCycle,
        );
        let frame = NSBox::initWithFrame(mtm.alloc(), rect);
        frame.setBoxType(NSBoxType::Custom);
        frame.setTitlePosition(NSTitlePosition::NoTitle);
        frame.setBorderWidth(BORDER_PT);
        frame.setCornerRadius(6.0);
        frame.setFillColor(&NSColor::clearColor());
        frame.setBorderColor(&NSColor::colorWithSRGBRed_green_blue_alpha(
            RGBA[0], RGBA[1], RGBA[2], RGBA[3],
        ));
        window.setContentView(Some(&frame));
        Overlay {
            app,
            window,
            frame,
            screen_h,
            shown: None,
        }
    }

    /// Frame a rectangle (global points, top-left origin), or hide the frame.
    pub fn show(&mut self, rect: Option<[f64; 4]>) {
        if rect == self.shown {
            return;
        }
        self.shown = rect;
        match rect {
            Some([x, y, w, h]) => {
                let r = NSRect::new(NSPoint::new(x, self.screen_h - y - h), NSSize::new(w, h));
                self.window.setFrame_display(r, true);
                self.frame.setNeedsDisplay(true);
                self.window.orderFrontRegardless();
            }
            None => self.window.orderOut(None),
        }
    }

    /// Handle pending window-server events, waiting up to `timeout` for one.
    pub fn pump(&self, timeout: Duration) {
        let until = NSDate::dateWithTimeIntervalSinceNow(timeout.as_secs_f64());
        loop {
            // SAFETY: called on the main thread with a valid run loop mode.
            let event = unsafe {
                self.app.nextEventMatchingMask_untilDate_inMode_dequeue(
                    NSEventMask::Any,
                    Some(&until),
                    NSDefaultRunLoopMode,
                    true,
                )
            };
            match event {
                Some(e) => self.app.sendEvent(&e),
                None => break,
            }
        }
    }
}
