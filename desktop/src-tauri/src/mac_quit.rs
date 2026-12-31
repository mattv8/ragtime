//! AppKit application termination does not pass through Tauri's window close request.
use objc2::{
    ffi,
    runtime::{AnyClass, AnyObject, Imp, ProtocolObject, Sel},
    sel, Encode, Encoding, MainThreadMarker,
};
use objc2_app_kit::{NSApplication, NSApplicationDelegate, NSApplicationTerminateReply};
use std::{ffi::CStr, sync::OnceLock};

const UNAVAILABLE: &str = "Cannot install the macOS quit handler";
static REQUEST: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

// AppKit can dispatch the selector even when the protocol object isn't registered.
// Check the public binding at compile time, without calling the optional method.
const _: fn(
    &ProtocolObject<dyn NSApplicationDelegate>,
    &NSApplication,
) -> NSApplicationTerminateReply = NSApplicationDelegate::applicationShouldTerminate;

// objc2's compact method encoding: return value, self, _cmd, sender (no frame offsets).
const TERMINATE_TYPES: &CStr = match (
    NSApplicationTerminateReply::ENCODING,
    <*mut AnyObject>::ENCODING,
    Sel::ENCODING,
    <*mut NSApplication>::ENCODING,
) {
    (Encoding::ULongLong, Encoding::Object, Encoding::Sel, Encoding::Object) => c"Q@:@",
    _ => panic!("unsupported AppKit termination ABI"),
};

pub(super) fn arm(request: impl Fn() + Send + Sync + 'static) {
    REQUEST.get_or_init(|| Box::new(request));
}

// Never wait in AppKit or allow a second quit while shutdown is pending.
// After the child is reaped, AppHandle::exit uses Tao's stop: path instead.
extern "C" fn should_terminate(
    _: *mut AnyObject,
    _: Sel,
    _: *mut NSApplication,
) -> NSApplicationTerminateReply {
    if let Err(panic) = std::panic::catch_unwind(|| {
        if let Some(request) = REQUEST.get() {
            request();
        }
    }) {
        // A user-defined panic payload can itself panic on drop. Never unwind into AppKit.
        std::mem::forget(panic);
    }
    NSApplicationTerminateReply::TerminateCancel
}

pub(super) fn install() -> Result<(), &'static str> {
    let main = MainThreadMarker::new().ok_or(UNAVAILABLE)?;
    let app = NSApplication::sharedApplication(main);
    let delegate = app.delegate().ok_or(UNAVAILABLE)?;
    let object: &AnyObject = (*delegate).as_ref();
    // Tao owns this single delegate. Do not substitute a proxy or extend an unrelated class.
    add_method(object.class(), c"TaoAppDelegateParent")
}

fn add_method(class: &AnyClass, expected: &CStr) -> Result<(), &'static str> {
    let selector = sel!(applicationShouldTerminate:);
    if class.name() != expected
        || class.instance_method(selector).is_some()
        || class.responds_to(selector)
    {
        return Err(UNAVAILABLE);
    }
    // SAFETY: AppKit declares -(NSUInteger)applicationShouldTerminate:(NSApplication *).
    // Objective-C supplies self and _cmd. class_addMethod never replaces an existing method.
    type Callback =
        extern "C" fn(*mut AnyObject, Sel, *mut NSApplication) -> NSApplicationTerminateReply;
    let added = unsafe {
        let callback = std::mem::transmute::<Callback, Imp>(should_terminate);
        ffi::class_addMethod(
            std::ptr::from_ref(class).cast_mut(),
            selector,
            callback,
            TERMINATE_TYPES.as_ptr(),
        )
    };
    if !added.as_bool()
        || class
            .verify_sel::<(&NSApplication,), NSApplicationTerminateReply>(selector)
            .is_err()
    {
        return Err(UNAVAILABLE);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2::{class, msg_send, rc::Retained, runtime::ClassBuilder};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn only_adds_a_missing_method_and_always_vetoes_immediate_termination() {
        static REQUESTS: AtomicUsize = AtomicUsize::new(0);
        let name = c"RagtimeQuitTestDelegate";
        let class = ClassBuilder::new(name, class!(NSObject))
            .unwrap()
            .register();
        assert!(add_method(class, c"NotTheDelegate").is_err());
        let selector = sel!(applicationShouldTerminate:);
        assert!(!class.responds_to(selector));
        add_method(class, name).unwrap();
        let installed = class.instance_method(selector).unwrap().implementation();
        assert!(add_method(class, name).is_err());
        let child = c"RagtimeQuitTestChild";
        let subclass = ClassBuilder::new(child, class).unwrap().register();
        assert!(add_method(subclass, child).is_err());
        assert!(!subclass
            .instance_methods()
            .iter()
            .any(|m| m.name() == selector));
        assert!(std::ptr::fn_addr_eq(
            installed,
            class.instance_method(selector).unwrap().implementation()
        ));

        // SAFETY: The fixture is an NSObject subclass. Its handler never dereferences the sender.
        let object: Retained<AnyObject> = unsafe { msg_send![class, new] };
        let request = || {
            let reply: NSApplicationTerminateReply =
                unsafe { msg_send![&*object, applicationShouldTerminate: &*object] };
            assert_eq!(reply, NSApplicationTerminateReply::TerminateCancel);
        };
        request(); // The early profile retry dialog still owns startup.
        arm(|| {
            if REQUESTS.fetch_add(1, Ordering::SeqCst) == 1 {
                panic!("injected quit failure");
            }
        });
        request();
        request(); // Panic is contained at the Objective-C boundary.
        request();
        assert_eq!(REQUESTS.load(Ordering::SeqCst), 3);
    }
}
