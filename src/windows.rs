//! On-screen windows, front to back, from the window server (owners and bounds need no extra
//! permission).

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_core_foundation::CFArray;
use objc2_core_graphics::{CGWindowListCopyWindowInfo, CGWindowListOption, kCGNullWindowID};
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

#[derive(Clone, Debug)]
pub struct WindowInfo {
    pub pid: i32,
    pub owner: String,
    /// The window's title (empty without the screen recording permission).
    pub title: String,
    /// Window layer: 0 for normal app windows; menus, the dock and overlays are higher.
    pub layer: i64,
    /// x, y, width, height in global points (top-left origin of the main display).
    pub bounds: [f64; 4],
}

impl WindowInfo {
    pub fn contains(&self, p: [f64; 2]) -> bool {
        let [x, y, w, h] = self.bounds;
        p[0] >= x && p[0] < x + w && p[1] >= y && p[1] < y + h
    }
}

type Dict = NSDictionary<NSString, AnyObject>;

fn get(d: &Dict, key: &str) -> Option<Retained<AnyObject>> {
    d.objectForKey(&NSString::from_str(key))
}

fn number(d: &Dict, key: &str) -> Option<f64> {
    get(d, key)?.downcast::<NSNumber>().ok().map(|n| n.as_f64())
}

/// Every on-screen window, front-most first.
pub fn on_screen() -> Vec<WindowInfo> {
    let Some(list) = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    ) else {
        return Vec::new();
    };
    let cf: &CFArray = &list;
    // SAFETY: a CFArray of CFDictionary is toll-free bridged to an NSArray of NSDictionary, and
    // `list` outlives `array`.
    let array: &NSArray<Dict> = unsafe { &*(cf as *const CFArray as *const NSArray<Dict>) };
    let mut out = Vec::new();
    for d in array.iter() {
        let bounds = get(&d, "kCGWindowBounds")
            .and_then(|b| b.downcast::<NSDictionary>().ok())
            // SAFETY: the window server's bounds dictionary has string keys.
            .map(|b| unsafe { Retained::cast_unchecked::<Dict>(b) });
        let Some(b) = bounds else { continue };
        let owner = get(&d, "kCGWindowOwnerName")
            .and_then(|o| o.downcast::<NSString>().ok())
            .map(|s| s.to_string())
            .unwrap_or_default();
        let title = get(&d, "kCGWindowName")
            .and_then(|o| o.downcast::<NSString>().ok())
            .map(|s| s.to_string())
            .unwrap_or_default();
        out.push(WindowInfo {
            pid: number(&d, "kCGWindowOwnerPID").unwrap_or(0.0) as i32,
            owner,
            title,
            layer: number(&d, "kCGWindowLayer").unwrap_or(0.0) as i64,
            bounds: ["X", "Y", "Width", "Height"].map(|k| number(&b, k).unwrap_or(0.0)),
        });
    }
    out
}

/// The front-most normal app window under a point.
pub fn front_at(windows: &[WindowInfo], p: [f64; 2]) -> Option<&WindowInfo> {
    windows.iter().find(|w| w.layer == 0 && w.contains(p))
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "needs a window server"]
    fn lists_windows() {
        let w = super::on_screen();
        for x in &w {
            println!("{x:?}");
        }
        assert!(!w.is_empty());
    }
}
