//! The lang items a `no_std` static/shared library has to carry.
//!
//! A Rust library normally leaves both to the final binary, but a C or C++ host cannot define Rust
//! lang items, so the build without `std` provides them itself. `std` builds don't have
//! this module. The allocator forwards to the C runtime the host already links; panics abort.

#![allow(unsafe_code)]

use core::alloc::{GlobalAlloc, Layout};

unsafe extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn free(ptr: *mut u8);
    fn abort() -> !;
}

/// Forwards to the host C allocator. Only pointer alignment is assumed from `malloc`; stricter
/// alignments are over-allocated and aligned by hand, with the original
/// pointer stored in the word just below the returned address.
struct HostAlloc;

const MALLOC_ALIGN: usize = core::mem::align_of::<usize>();

// SAFETY: `alloc` returns NULL or a block of `layout`'s size and alignment, and `dealloc` frees what it returned.
unsafe impl GlobalAlloc for HostAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= MALLOC_ALIGN {
            // SAFETY: C's allocator takes any size.
            return unsafe { malloc(layout.size()) };
        }
        let Some(padded) = layout.size().checked_add(layout.align() + core::mem::size_of::<usize>()) else {
            return core::ptr::null_mut();
        };
        // SAFETY: C's allocator takes any size.
        let raw = unsafe { malloc(padded) };
        if raw.is_null() {
            return raw;
        }
        // SAFETY: `padded` has a word and `layout.align()` bytes beside the size.
        let reserved = unsafe { raw.add(core::mem::size_of::<*mut u8>()) };
        // SAFETY: less than `layout.align()` more, still inside the block.
        let aligned = unsafe { reserved.add(reserved.align_offset(layout.align())) };
        // SAFETY: `aligned` is at least one word above `raw`.
        let below = unsafe { (aligned as *mut *mut u8).sub(1) };
        // SAFETY: inside the padded block; `aligned` is at least word-aligned.
        unsafe { below.write(raw) };
        aligned
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.align() <= MALLOC_ALIGN {
            // SAFETY: `alloc` got this pointer from `malloc`.
            unsafe { free(ptr) };
        } else {
            // SAFETY: `alloc` stored the original pointer in the word just below the address it returned.
            let below = unsafe { (ptr as *mut *mut u8).sub(1) };
            // SAFETY: as above.
            let raw = unsafe { below.read() };
            // SAFETY: `raw` is what `malloc` returned.
            unsafe { free(raw) };
        }
    }
}

#[global_allocator]
static ALLOCATOR: HostAlloc = HostAlloc;

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    // No message: formatting would pull in core::fmt, which a no_std build tries to leave out.
    // SAFETY: C's abort.
    unsafe { abort() }
}

/// Builds abort on panic, but Android's precompiled `core`/`alloc` still reference this symbol.
#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}
