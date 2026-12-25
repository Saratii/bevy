//! LOCAL MEASUREMENT ONLY, not for upstream.
//!
//! Whole-frame GPU timestamps: one written before the first command buffer of
//! each frame, one after its last, and the CPU time between frames. Enabled by
//! `BEVY_FRAME_TIMING=1`. Every report period it logs the average frame time,
//! the GPU time from the first to the last timestamp of a frame, and the GPU
//! idle time from the end of one frame to the start of the next.

use crate::renderer::{PendingCommandBuffers, RenderDevice, RenderQueue};
use bevy_ecs::prelude::*;
use bevy_log::info;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

const RING: usize = 16;
const REPORT_SECONDS: f32 = 2.0;

/// Label printed with each report. Measurement code sets it to the mode under test.
#[derive(Resource, Clone, Copy, PartialEq, Eq)]
pub struct FrameTimingLabel(pub &'static str);

#[derive(Default)]
struct Accum {
    frames: u32,
    cpu_seconds: f32,
    gpu_frames: u32,
    gpu_span_ns: f64,
    gap_frames: u32,
    gap_ns: f64,
}

#[derive(Resource)]
pub struct FrameTiming {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: Vec<wgpu::Buffer>,
    /// Slot holds a frame whose readback has been requested and not consumed.
    in_flight: [Option<u64>; RING],
    ready: Arc<[AtomicBool; RING]>,
    /// Slot of the current frame, if this frame is measured.
    current: Option<usize>,
    frame: u64,
    period_ns: f64,
    last_end: Option<(u64, u64)>,
    last_cpu: Option<Instant>,
    report_start: Option<Instant>,
    label: &'static str,
    accum: Accum,
}

impl FrameTiming {
    pub fn new(device: &RenderDevice, queue: &RenderQueue) -> Option<Self> {
        if std::env::var("BEVY_FRAME_TIMING").ok().as_deref() != Some("1") {
            return None;
        }
        let device = device.wgpu_device();
        if !device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
        {
            bevy_log::warn!("BEVY_FRAME_TIMING: no TIMESTAMP_QUERY_INSIDE_ENCODERS");
            return None;
        }
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("frame_timing"),
            ty: wgpu::QueryType::Timestamp,
            count: (RING * 2) as u32,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_timing_resolve"),
            size: (RING as u64) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = (0..RING)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame_timing_readback"),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Some(Self {
            query_set,
            resolve,
            readback,
            in_flight: [None; RING],
            ready: Arc::new(core::array::from_fn(|_| AtomicBool::new(false))),
            current: None,
            frame: 0,
            period_ns: queue.get_timestamp_period() as f64,
            last_end: None,
            last_cpu: None,
            report_start: None,
            label: "main",
            accum: Accum::default(),
        })
    }

    /// Reads back finished slots, in frame order.
    fn collect(&mut self) {
        let mut done: Vec<(u64, usize)> = (0..RING)
            .filter_map(|slot| {
                let frame = self.in_flight[slot]?;
                self.ready[slot]
                    .load(Ordering::Acquire)
                    .then_some((frame, slot))
            })
            .collect();
        done.sort();
        for (frame, slot) in done {
            let buffer = &self.readback[slot];
            let (begin, end) = {
                let Ok(data) = buffer.slice(..).get_mapped_range() else {
                    continue;
                };
                let begin = u64::from_le_bytes(data[0..8].try_into().unwrap());
                let end = u64::from_le_bytes(data[8..16].try_into().unwrap());
                (begin, end)
            };
            buffer.unmap();
            self.ready[slot].store(false, Ordering::Release);
            self.in_flight[slot] = None;

            if end > begin {
                self.accum.gpu_frames += 1;
                self.accum.gpu_span_ns += (end - begin) as f64 * self.period_ns;
            }
            if let Some((last_frame, last_end)) = self.last_end
                && last_frame + 1 == frame
                && begin >= last_end
            {
                self.accum.gap_frames += 1;
                self.accum.gap_ns += (begin - last_end) as f64 * self.period_ns;
            }
            self.last_end = Some((frame, end));
        }
    }

    fn report(&mut self) {
        let a = core::mem::take(&mut self.accum);
        if a.frames == 0 {
            return;
        }
        let frame_ms = a.cpu_seconds * 1000.0 / a.frames as f32;
        let span_ms = a.gpu_span_ns / a.gpu_frames.max(1) as f64 / 1e6;
        let gap_ms = a.gap_ns / a.gap_frames.max(1) as f64 / 1e6;
        info!(
            "frame_timing [{}] frame {:.2} ms | gpu {:.2} ms | gpu idle {:.2} ms | busy {:.1}% ({} frames, {} gpu, {} gaps)",
            self.label,
            frame_ms,
            span_ms,
            gap_ms,
            100.0 * span_ms / (span_ms + gap_ms),
            a.frames,
            a.gpu_frames,
            a.gap_frames,
        );
    }
}

/// Runs in [`super::RenderGraphSystems::Begin`]: writes the frame's first timestamp.
pub fn frame_timing_begin(
    timing: Option<ResMut<FrameTiming>>,
    mode: Option<Res<crate::view::SwapChainAcquireMode>>,
    device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let Some(mut timing) = timing else {
        return;
    };
    let timing = &mut *timing;
    timing.collect();

    let now = Instant::now();
    let label = match mode.as_deref() {
        Some(crate::view::SwapChainAcquireMode::Late) => "late",
        Some(crate::view::SwapChainAcquireMode::Early) => "early",
        None => "main",
    };
    let start = *timing.report_start.get_or_insert(now);
    if label != timing.label {
        // Start a fresh report for the new mode, and drop the first frames,
        // which still overlap the old one.
        timing.report();
        timing.label = label;
        timing.report_start = Some(now);
        timing.last_cpu = None;
        timing.last_end = None;
        timing.accum = Accum::default();
    } else if (now - start).as_secs_f32() >= REPORT_SECONDS {
        timing.report();
        timing.report_start = Some(now);
    }
    if let Some(last) = timing.last_cpu {
        timing.accum.frames += 1;
        timing.accum.cpu_seconds += (now - last).as_secs_f32();
    }
    timing.last_cpu = Some(now);

    timing.frame += 1;
    let slot = (timing.frame as usize) % RING;
    if timing.in_flight[slot].is_some() {
        timing.current = None;
        return;
    }
    timing.current = Some(slot);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame_timing_begin"),
        });
    encoder.write_timestamp(&timing.query_set, (slot * 2) as u32);
    pending.push([encoder.finish()]);
}

/// Called by `render_system` after the frame's last submission, before present.
pub fn frame_timing_end(world: &mut World) {
    let Some(mut timing) = world.remove_resource::<FrameTiming>() else {
        return;
    };
    if let Some(slot) = timing.current.take() {
        let device = world.resource::<RenderDevice>();
        let queue = world.resource::<RenderQueue>();
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_timing_end"),
            });
        let first = (slot * 2) as u32;
        encoder.write_timestamp(&timing.query_set, first + 1);
        encoder.resolve_query_set(
            &timing.query_set,
            first..first + 2,
            &timing.resolve,
            slot as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
        );
        encoder.copy_buffer_to_buffer(
            &timing.resolve,
            slot as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
            &timing.readback[slot],
            0,
            16,
        );
        queue.submit([encoder.finish()]);
        let ready = timing.ready.clone();
        timing.readback[slot].map_async(wgpu::MapMode::Read, .., move |result| {
            if result.is_ok() {
                ready[slot].store(true, Ordering::Release);
            }
        });
        timing.in_flight[slot] = Some(timing.frame);
    }
    world.insert_resource(timing);
}

/// Busy-waits `BEVY_SPIN_MS` milliseconds. Runs in [`crate::RenderSystems::Queue`], after
/// `prepare_windows`.
pub fn spin(mut ms: bevy_ecs::system::Local<Option<f32>>) {
    let ms = *ms.get_or_insert_with(|| {
        std::env::var("BEVY_SPIN_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    });
    if ms > 0.0 {
        let start = Instant::now();
        while start.elapsed().as_secs_f32() * 1000.0 < ms {
            core::hint::spin_loop();
        }
    }
}
