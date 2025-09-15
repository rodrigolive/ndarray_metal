// ndarray_metal: minimal ndarray-like Array2<f32> backed by Metal (macOS).
// Focused API: Array2<f32>, Axis, s! macro; zeros/ones/from_shape_vec/from_shape_fn,
// mean_axis/std_axis on Axis(0|1), row().to_owned(), shape(), insert_axis(), and simple slicing.

#![allow(clippy::too_many_arguments)]

use std::marker::PhantomData;
use std::sync::Mutex;

use lazy_static::lazy_static;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

// Public API: Axis + s! macro

#[derive(Copy, Clone, Debug)]
pub struct Axis(pub usize);

#[derive(Clone, Debug)]
pub enum SliceSpec {
    All,                 // s![.., ..]
    Row(usize),          // s![i, ..]
    Col(usize),          // s![.., j]
    Index(usize, usize), // s![i, j]
}

#[macro_export]
macro_rules! s {
    (.., ..) => { $crate::SliceSpec::All };
    ($i:expr, ..) => { $crate::SliceSpec::Row($i) };
    (.., $j:expr) => { $crate::SliceSpec::Col($j) };
    ($i:expr, $j:expr) => { $crate::SliceSpec::Index($i, $j) };
}

// Internal: Metal context + kernels

struct MetalCtx {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipe_mean_rows: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipe_mean_cols: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipe_std_rows: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipe_std_cols: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipe_copy_row: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipe_copy_col: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipe_copy_rect: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

unsafe impl Send for MetalCtx {}
unsafe impl Sync for MetalCtx {}

lazy_static! {
    static ref CTX: Mutex<MetalCtx> = Mutex::new({
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("queue");
        let msl = NSString::from_str(MSL_SRC);
        let opts = MTLCompileOptions::new();
        let lib = device
            .newLibraryWithSource_options_error(&msl, Some(&opts))
            .expect("Metal compile library");

        let pipe_mean_rows = {
            let f = lib
                .newFunctionWithName(&NSString::from_str("reduce_mean_rows"))
                .expect("fn");
            device
                .newComputePipelineStateWithFunction_error(&f)
                .expect("pipeline")
        };
        let pipe_mean_cols = {
            let f = lib
                .newFunctionWithName(&NSString::from_str("reduce_mean_cols"))
                .expect("fn");
            device
                .newComputePipelineStateWithFunction_error(&f)
                .expect("pipeline")
        };
        let pipe_std_rows = {
            let f = lib
                .newFunctionWithName(&NSString::from_str("reduce_std_rows"))
                .expect("fn");
            device
                .newComputePipelineStateWithFunction_error(&f)
                .expect("pipeline")
        };
        let pipe_std_cols = {
            let f = lib
                .newFunctionWithName(&NSString::from_str("reduce_std_cols"))
                .expect("fn");
            device
                .newComputePipelineStateWithFunction_error(&f)
                .expect("pipeline")
        };
        let pipe_copy_row = {
            let f = lib
                .newFunctionWithName(&NSString::from_str("copy_row"))
                .expect("fn");
            device
                .newComputePipelineStateWithFunction_error(&f)
                .expect("pipeline")
        };
        let pipe_copy_col = {
            let f = lib
                .newFunctionWithName(&NSString::from_str("copy_col"))
                .expect("fn");
            device
                .newComputePipelineStateWithFunction_error(&f)
                .expect("pipeline")
        };
        let pipe_copy_rect = {
            let f = lib
                .newFunctionWithName(&NSString::from_str("copy_rect"))
                .expect("fn");
            device
                .newComputePipelineStateWithFunction_error(&f)
                .expect("pipeline")
        };

        MetalCtx {
            device: device.clone(),
            queue,
            pipe_mean_rows,
            pipe_mean_cols,
            pipe_std_rows,
            pipe_std_cols,
            pipe_copy_row,
            pipe_copy_col,
            pipe_copy_rect,
        }
    });
}

fn ctx() -> std::sync::MutexGuard<'static, MetalCtx> {
    CTX.lock().expect("Metal ctx poisoned")
}

const MSL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline uint idx(uint r, uint c, uint N) { return r * N + c; }

kernel void reduce_mean_rows(
    device const float* A [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint& M      [[buffer(2)]],
    constant uint& N      [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M) return;
    float s = 0.0f;
    for (uint j = 0; j < N; ++j) s += A[idx(gid, j, N)];
    out[gid] = s / (float)N;
}

kernel void reduce_mean_cols(
    device const float* A [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint& M      [[buffer(2)]],
    constant uint& N      [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float s = 0.0f;
    for (uint i = 0; i < M; ++i) s += A[idx(i, gid, N)];
    out[gid] = s / (float)M;
}

kernel void reduce_std_rows(
    device const float* A    [[buffer(0)]],
    device const float* mean [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& M         [[buffer(3)]],
    constant uint& N         [[buffer(4)]],
    constant float& ddof     [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M) return;
    float mu = mean[gid];
    float s2 = 0.0f;
    for (uint j = 0; j < N; ++j) {
        float d = A[idx(gid, j, N)] - mu;
        s2 += d * d;
    }
    float denom = max(1.0f, (float)N - ddof);
    out[gid] = sqrt(s2 / denom);
}

kernel void reduce_std_cols(
    device const float* A    [[buffer(0)]],
    device const float* mean [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& M         [[buffer(3)]],
    constant uint& N         [[buffer(4)]],
    constant float& ddof     [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float mu = mean[gid];
    float s2 = 0.0f;
    for (uint i = 0; i < M; ++i) {
        float d = A[idx(i, gid, N)] - mu;
        s2 += d * d;
    }
    float denom = max(1.0f, (float)M - ddof);
    out[gid] = sqrt(s2 / denom);
}

kernel void copy_row(
    device const float* A [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint& M      [[buffer(2)]],
    constant uint& N      [[buffer(3)]],
    constant uint& r      [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N || r >= M) return;
    out[gid] = A[idx(r, gid, N)];
}

kernel void copy_col(
    device const float* A [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint& M      [[buffer(2)]],
    constant uint& N      [[buffer(3)]],
    constant uint& c      [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M || c >= N) return;
    out[gid] = A[idx(gid, c, N)];
}

kernel void copy_rect(
    device const float* A [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint& M      [[buffer(2)]],
    constant uint& N      [[buffer(3)]],
    constant uint& r0     [[buffer(4)]],
    constant uint& r1     [[buffer(5)]],
    constant uint& c0     [[buffer(6)]],
    constant uint& c1     [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint ro = gid.y, co = gid.x;
    uint h = (r1 - r0);
    uint w = (c1 - c0);
    if (ro >= h || co >= w) return;
    uint r = r0 + ro;
    uint c = c0 + co;
    out[ro * w + co] = A[idx(r, c, N)];
}
"#;

#[inline]
unsafe fn mtlbuf_from_slice<T>(bytes: &[T]) -> Retained<ProtocolObject<dyn MTLBuffer>> {
    let ctx = ctx();
    let len = (bytes.len() * std::mem::size_of::<T>()) as usize;
    ctx.device
        .newBufferWithBytes_length_options(
            std::ptr::NonNull::new(bytes.as_ptr() as *mut _).unwrap(),
            len,
            MTLResourceOptions::StorageModeShared,
        )
        .expect("buffer")
}

#[inline]
unsafe fn mtlbuf_len(len_elems: usize) -> Retained<ProtocolObject<dyn MTLBuffer>> {
    let ctx = ctx();
    let len = (len_elems * std::mem::size_of::<f32>()) as usize;
    ctx.device
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
        .expect("buffer")
}

#[inline]
unsafe fn write_u32(val: u32) -> Retained<ProtocolObject<dyn MTLBuffer>> {
    mtlbuf_from_slice::<u32>(std::slice::from_raw_parts(&val as *const u32, 1))
}

#[inline]
unsafe fn write_f32(val: f32) -> Retained<ProtocolObject<dyn MTLBuffer>> {
    mtlbuf_from_slice::<f32>(std::slice::from_raw_parts(&val as *const f32, 1))
}

// Internal storage type for f32 arrays

#[derive(Clone)]
struct Array2F32 {
    m: usize,
    n: usize,
    buf: Retained<ProtocolObject<dyn MTLBuffer>>, // row-major M*N floats
}

impl std::fmt::Debug for Array2F32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Array2")
            .field("shape", &self.shape())
            .finish()
    }
}

impl Array2F32 {
    pub fn zeros(shape: (usize, usize)) -> Self {
        let (m, n) = shape;
        let buf = unsafe { mtlbuf_len(m * n) };
        unsafe {
            std::ptr::write_bytes(
                buf.contents().as_ptr() as *mut u8,
                0,
                m * n * std::mem::size_of::<f32>(),
            );
        }
        Self { m, n, buf }
    }

    pub fn ones(shape: (usize, usize)) -> Self {
        let (m, n) = shape;
        let v = vec![1.0f32; m * n];
        let buf = unsafe { mtlbuf_from_slice(&v) };
        Self { m, n, buf }
    }

    pub fn from_shape_vec(shape: (usize, usize), data: Vec<f32>) -> Result<Self, &'static str> {
        let (m, n) = shape;
        if data.len() != m * n {
            return Err("from_shape_vec: wrong data length");
        }
        let buf = unsafe { mtlbuf_from_slice(&data) };
        Ok(Self { m, n, buf })
    }

    pub fn from_shape_fn<F>(shape: (usize, usize), mut f: F) -> Self
    where
        F: FnMut((usize, usize)) -> f32,
    {
        let (m, n) = shape;
        let mut v = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                v.push(f((i, j)));
            }
        }
        let buf = unsafe { mtlbuf_from_slice(&v) };
        Self { m, n, buf }
    }

    #[inline]
    pub fn shape(&self) -> [usize; 2] {
        [self.m, self.n]
    }

    // Reductions

    pub fn mean_axis(&self, axis: Axis) -> Option<Array2F32> {
        let ctx = ctx();
        match axis.0 {
            1 => {
                let out = unsafe { mtlbuf_len(self.m) };
                let cmd = ctx.queue.commandBuffer().expect("cmd");
                let enc = cmd.computeCommandEncoder().expect("enc");
                enc.setComputePipelineState(&ctx.pipe_mean_rows);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.buf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*out), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.m as u32)), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.n as u32)), 0, 3);
                }
                let grid = MTLSize { width: self.m, height: 1, depth: 1 };
                let tg = MTLSize { width: 64, height: 1, depth: 1 };
                enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
                enc.endEncoding();
                cmd.commit();
                unsafe { cmd.waitUntilCompleted(); }
                Some(Array2F32 { m: self.m, n: 1, buf: out })
            }
            0 => {
                let out = unsafe { mtlbuf_len(self.n) };
                let cmd = ctx.queue.commandBuffer().expect("cmd");
                let enc = cmd.computeCommandEncoder().expect("enc");
                enc.setComputePipelineState(&ctx.pipe_mean_cols);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.buf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*out), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.m as u32)), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.n as u32)), 0, 3);
                }
                let grid = MTLSize { width: self.n, height: 1, depth: 1 };
                let tg = MTLSize { width: 64, height: 1, depth: 1 };
                enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
                enc.endEncoding();
                cmd.commit();
                unsafe { cmd.waitUntilCompleted(); }
                Some(Array2F32 { m: 1, n: self.n, buf: out })
            }
            _ => None,
        }
    }

    pub fn std_axis(&self, axis: Axis, ddof: f32) -> Option<Array2F32> {
        let ctx = ctx();
        match axis.0 {
            1 => {
                let mean = self.mean_axis(Axis(1)).unwrap();
                let out = unsafe { mtlbuf_len(self.m) };
                let cmd = ctx.queue.commandBuffer().expect("cmd");
                let enc = cmd.computeCommandEncoder().expect("enc");
                enc.setComputePipelineState(&ctx.pipe_std_rows);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.buf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*mean.buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*out), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.m as u32)), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.n as u32)), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&*write_f32(ddof)), 0, 5);
                }
                let grid = MTLSize { width: self.m, height: 1, depth: 1 };
                let tg = MTLSize { width: 64, height: 1, depth: 1 };
                enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
                enc.endEncoding();
                cmd.commit();
                unsafe { cmd.waitUntilCompleted(); }
                Some(Array2F32 { m: self.m, n: 1, buf: out })
            }
            0 => {
                let mean = self.mean_axis(Axis(0)).unwrap();
                let out = unsafe { mtlbuf_len(self.n) };
                let cmd = ctx.queue.commandBuffer().expect("cmd");
                let enc = cmd.computeCommandEncoder().expect("enc");
                enc.setComputePipelineState(&ctx.pipe_std_cols);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.buf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*mean.buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*out), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.m as u32)), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&*write_u32(self.n as u32)), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&*write_f32(ddof)), 0, 5);
                }
                let grid = MTLSize { width: self.n, height: 1, depth: 1 };
                let tg = MTLSize { width: 64, height: 1, depth: 1 };
                enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
                enc.endEncoding();
                cmd.commit();
                unsafe { cmd.waitUntilCompleted(); }
                Some(Array2F32 { m: 1, n: self.n, buf: out })
            }
            _ => None,
        }
    }

    // No-op for this shim; reductions already return 2D views.
    pub fn insert_axis(self, _axis: Axis) -> Array2F32 {
        self
    }

    // Views / slicing

    pub fn row(&self, i: usize) -> RowRef<'_> {
        assert!(i < self.m);
        RowRef { parent: self, i }
    }

    pub fn slice(&self, spec: SliceSpec) -> Array2F32 {
        match spec {
            SliceSpec::All => self.clone(),
            SliceSpec::Row(i) => self.row_owned(i),
            SliceSpec::Col(j) => self.col_owned(j),
            SliceSpec::Index(i, j) => self.rect_owned(i, i + 1, j, j + 1),
        }
    }

    fn col_owned(&self, j: usize) -> Array2F32 {
        assert!(j < self.n);
        let ctx = ctx();
        let out = unsafe { mtlbuf_len(self.m) };
        let cmd = ctx.queue.commandBuffer().expect("cmd");
        let enc = cmd.computeCommandEncoder().expect("enc");
        enc.setComputePipelineState(&ctx.pipe_copy_col);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*out), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.m as u32)), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.n as u32)), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(j as u32)), 0, 4);
        }
        let grid = MTLSize { width: self.m, height: 1, depth: 1 };
        let tg = MTLSize { width: 64, height: 1, depth: 1 };
        enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();
        cmd.commit();
        unsafe { cmd.waitUntilCompleted(); }
        Array2F32 { m: self.m, n: 1, buf: out }
    }

    fn rect_owned(&self, r0: usize, r1: usize, c0: usize, c1: usize) -> Array2F32 {
        assert!(r0 <= r1 && r1 <= self.m && c0 <= c1 && c1 <= self.n);
        let h = r1 - r0;
        let w = c1 - c0;
        let ctx = ctx();
        let out = unsafe { mtlbuf_len(h * w) };
        let cmd = ctx.queue.commandBuffer().expect("cmd");
        let enc = cmd.computeCommandEncoder().expect("enc");
        enc.setComputePipelineState(&ctx.pipe_copy_rect);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*out), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.m as u32)), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.n as u32)), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(r0 as u32)), 0, 4);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(r1 as u32)), 0, 5);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(c0 as u32)), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(c1 as u32)), 0, 7);
        }
        let grid = MTLSize { width: w, height: h, depth: 1 };
        let tg = MTLSize { width: w.min(16), height: h.min(16), depth: 1 };
        enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();
        cmd.commit();
        unsafe { cmd.waitUntilCompleted(); }
        Array2F32 { m: h, n: w, buf: out }
    }

    fn row_owned(&self, i: usize) -> Array2F32 {
        assert!(i < self.m);
        let ctx = ctx();
        let out = unsafe { mtlbuf_len(self.n) };
        let cmd = ctx.queue.commandBuffer().expect("cmd");
        let enc = cmd.computeCommandEncoder().expect("enc");
        enc.setComputePipelineState(&ctx.pipe_copy_row);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*out), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.m as u32)), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.n as u32)), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(i as u32)), 0, 4);
        }
        let grid = MTLSize { width: self.n, height: 1, depth: 1 };
        let tg = MTLSize { width: 64, height: 1, depth: 1 };
        enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();
        cmd.commit();
        unsafe { cmd.waitUntilCompleted(); }
        Array2F32 { m: 1, n: self.n, buf: out }
    }

    // Copy to CPU
    pub fn to_vec(&self) -> Vec<f32> {
        let len = self.m * self.n;
        unsafe {
            std::slice::from_raw_parts(self.buf.contents().as_ptr() as *const f32, len).to_vec()
        }
    }
}

pub struct RowRef<'a> {
    parent: &'a Array2F32,
    i: usize,
}

impl<'a> RowRef<'a> {
    pub fn to_owned(&self) -> Array2<f32> {
        let ctx = ctx();
        let out = unsafe { mtlbuf_len(self.parent.n) };
        let cmd = ctx.queue.commandBuffer().expect("cmd");
        let enc = cmd.computeCommandEncoder().expect("enc");
        enc.setComputePipelineState(&ctx.pipe_copy_row);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.parent.buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*out), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.parent.m as u32)), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.parent.n as u32)), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*write_u32(self.i as u32)), 0, 4);
        }
        let grid = MTLSize { width: self.parent.n, height: 1, depth: 1 };
        let tg = MTLSize { width: 64, height: 1, depth: 1 };
        enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();
        cmd.commit();
        unsafe { cmd.waitUntilCompleted(); }
        Array2 { inner: Array2F32 { m: 1, n: self.parent.n, buf: out }, _t: PhantomData }
    }
}

// Public wrapper so external code can write Array2<f32>

#[derive(Clone)]
pub struct Array2<T = f32> {
    inner: Array2F32,
    _t: PhantomData<T>,
}

impl std::fmt::Debug for Array2<f32> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl Array2<f32> {
    pub fn zeros(shape: (usize, usize)) -> Self {
        Self { inner: Array2F32::zeros(shape), _t: PhantomData }
    }

    pub fn ones(shape: (usize, usize)) -> Self {
        Self { inner: Array2F32::ones(shape), _t: PhantomData }
    }

    pub fn from_shape_vec(shape: (usize, usize), data: Vec<f32>) -> Result<Self, &'static str> {
        Ok(Self { inner: Array2F32::from_shape_vec(shape, data)?, _t: PhantomData })
    }

    pub fn from_shape_fn<F>(shape: (usize, usize), f: F) -> Self
    where
        F: FnMut((usize, usize)) -> f32,
    {
        Self { inner: Array2F32::from_shape_fn(shape, f), _t: PhantomData }
    }

    pub fn shape(&self) -> [usize; 2] {
        self.inner.shape()
    }

    pub fn mean_axis(&self, axis: Axis) -> Option<Array2<f32>> {
        self.inner.mean_axis(axis).map(|inner| Array2 { inner, _t: PhantomData })
    }

    pub fn std_axis(&self, axis: Axis, ddof: f32) -> Option<Array2<f32>> {
        self.inner.std_axis(axis, ddof).map(|inner| Array2 { inner, _t: PhantomData })
    }

    pub fn insert_axis(self, _axis: Axis) -> Array2<f32> { self }

    pub fn row(&self, i: usize) -> RowRef<'_> { self.inner.row(i) }

    pub fn slice(&self, spec: SliceSpec) -> Array2<f32> {
        let inner = self.inner.slice(spec);
        Array2 { inner, _t: PhantomData }
    }

    pub fn to_vec(&self) -> Vec<f32> { self.inner.to_vec() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zeros() {
        let arr: Array2<f32> = Array2::zeros((2, 3));
        assert_eq!(arr.shape(), [2, 3]);
        assert_eq!(arr.to_vec(), vec![0.0; 6]);
    }

    #[test]
    fn test_ones() {
        let arr = Array2::ones((2, 3));
        assert_eq!(arr.shape(), [2, 3]);
        assert_eq!(arr.to_vec(), vec![1.0; 6]);
    }

    #[test]
    fn test_from_shape_vec() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let arr = Array2::from_shape_vec((2, 3), data).unwrap();
        assert_eq!(arr.shape(), [2, 3]);
        assert_eq!(arr.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_from_shape_vec_wrong_len() {
        let data = vec![1.0, 2.0];
        assert!(Array2::from_shape_vec((2, 3), data).is_err());
    }

    #[test]
    fn test_from_shape_fn() {
        let arr = Array2::from_shape_fn((2, 3), |(i, j)| (i * 3 + j) as f32);
        assert_eq!(arr.shape(), [2, 3]);
        assert_eq!(arr.to_vec(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_mean_axis_1() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let mean = arr.mean_axis(Axis(1)).unwrap();
        assert_eq!(mean.shape(), [2, 1]);
        assert_eq!(mean.to_vec(), vec![2.0, 5.0]);
    }

    #[test]
    fn test_mean_axis_0() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let mean = arr.mean_axis(Axis(0)).unwrap();
        assert_eq!(mean.shape(), [1, 3]);
        assert_eq!(mean.to_vec(), vec![2.5, 3.5, 4.5]);
    }

    #[test]
    fn test_std_axis_1() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let std = arr.std_axis(Axis(1), 0.0).unwrap();
        assert_eq!(std.shape(), [2, 1]);
        let v = std.to_vec();
        assert!((v[0] - 0.81649655).abs() < 1e-5);
        assert!((v[1] - 0.81649655).abs() < 1e-5);
    }

    #[test]
    fn test_row() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let row = arr.row(0).to_owned();
        assert_eq!(row.shape(), [1, 3]);
        assert_eq!(row.to_vec(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_slice_row_variant() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let sliced = arr.slice(SliceSpec::Row(0));
        assert_eq!(sliced.shape(), [1, 3]);
        assert_eq!(sliced.to_vec(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_slice_col_variant() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let sliced = arr.slice(SliceSpec::Col(1));
        assert_eq!(sliced.shape(), [2, 1]);
        assert_eq!(sliced.to_vec(), vec![2.0, 5.0]);
    }

    #[test]
    fn test_slice_index_variant() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let sliced = arr.slice(SliceSpec::Index(1, 2));
        assert_eq!(sliced.shape(), [1, 1]);
        assert_eq!(sliced.to_vec(), vec![6.0]);
    }

    #[test]
    fn test_slice_row_macro() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let sliced = arr.slice(s![0, ..]);
        assert_eq!(sliced.shape(), [1, 3]);
        assert_eq!(sliced.to_vec(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_slice_col_macro() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let sliced = arr.slice(s![.., 1]);
        assert_eq!(sliced.shape(), [2, 1]);
        assert_eq!(sliced.to_vec(), vec![2.0, 5.0]);
    }

    #[test]
    fn test_slice_index_macro() {
        let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let sliced = arr.slice(s![1, 2]);
        assert_eq!(sliced.shape(), [1, 1]);
        assert_eq!(sliced.to_vec(), vec![6.0]);
    }
}
