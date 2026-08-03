//! Non-blocking OpenGL elapsed-time query ring.

use std::{sync::Arc, time::Duration};

use glow::HasContext as _;

const QUERY_SLOTS: usize = 4;

struct Slot {
    query: glow::Query,
    pending: bool,
}

pub struct GpuTimer {
    gl: Arc<glow::Context>,
    slots: Vec<Slot>,
    active: Option<usize>,
    cursor: usize,
    latest: Option<Duration>,
}

impl GpuTimer {
    pub fn new(gl: Arc<glow::Context>) -> Self {
        let version = gl.version();
        let extensions = gl.supported_extensions();
        let supported = (!version.is_embedded && (version.major, version.minor) >= (3, 3))
            || extensions.contains("GL_EXT_disjoint_timer_query")
            || extensions.contains("GL_EXT_disjoint_timer_query_webgl2");
        let mut slots = Vec::new();
        if supported {
            for _ in 0..QUERY_SLOTS {
                match unsafe { gl.create_query() } {
                    Ok(query) => slots.push(Slot {
                        query,
                        pending: false,
                    }),
                    Err(_) => {
                        for slot in slots.drain(..) {
                            unsafe { gl.delete_query(slot.query) };
                        }
                        break;
                    }
                }
            }
        }
        Self {
            gl,
            slots,
            active: None,
            cursor: 0,
            latest: None,
        }
    }

    pub fn begin(&mut self) {
        self.poll();
        if self.active.is_some() || self.slots.is_empty() {
            return;
        }
        for offset in 0..self.slots.len() {
            let index = (self.cursor + offset) % self.slots.len();
            if !self.slots[index].pending {
                unsafe {
                    self.gl
                        .begin_query(glow::TIME_ELAPSED, self.slots[index].query)
                };
                self.active = Some(index);
                self.cursor = (index + 1) % self.slots.len();
                break;
            }
        }
    }

    pub fn end(&mut self) {
        if let Some(index) = self.active.take() {
            unsafe { self.gl.end_query(glow::TIME_ELAPSED) };
            self.slots[index].pending = true;
        }
    }

    pub fn latest(&self) -> Option<Duration> {
        self.latest
    }

    pub fn is_supported(&self) -> bool {
        !self.slots.is_empty()
    }

    fn poll(&mut self) {
        for slot in &mut self.slots {
            if slot.pending
                && unsafe {
                    self.gl
                        .get_query_parameter_u32(slot.query, glow::QUERY_RESULT_AVAILABLE)
                } != 0
            {
                let nanoseconds = unsafe {
                    self.gl
                        .get_query_parameter_u64(slot.query, glow::QUERY_RESULT)
                };
                self.latest = Some(Duration::from_nanos(nanoseconds));
                slot.pending = false;
            }
        }
    }
}

impl Drop for GpuTimer {
    fn drop(&mut self) {
        if self.active.take().is_some() {
            unsafe { self.gl.end_query(glow::TIME_ELAPSED) };
        }
        for slot in self.slots.drain(..) {
            unsafe { self.gl.delete_query(slot.query) };
        }
    }
}
