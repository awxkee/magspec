/*
 * // Copyright (c) Radzivon Bartoshyk 2/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::error::try_vec;
use crate::mla::fmla;
use crate::{BufferStoreMut, MagspecError, StftExecutor, StftFrameMut, StftOptions, StftSample};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use std::sync::Arc;
use zaft::R2CFftExecutor;

/// Target size of the per-block output buffer. Frames are transformed in
/// blocks and then written out together, so each output row receives a
/// contiguous run instead of one scattered element per frame.
const BLOCK_BYTES: usize = 256 * 1024;
const MAX_BLOCK_FRAMES: usize = 16;
const FRAME_GROUP: usize = 4;

/// Number of frames to process per block when each frame occupies `frame_bytes`.
#[inline]
pub(crate) fn block_frames(frame_bytes: usize) -> usize {
    let frames = (BLOCK_BYTES / frame_bytes.max(1)).clamp(1, MAX_BLOCK_FRAMES);
    // Avoid a scalar tail on every block when the byte budget allows it.
    if frames < FRAME_GROUP {
        frames
    } else {
        frames - frames % FRAME_GROUP
    }
}

pub(crate) struct StftExecutorImplReal<T> {
    fft_r2c: Arc<dyn R2CFftExecutor<T> + Send + Sync>,
    /// FFT / window size (must match engine size)
    fft_size: usize,
    /// Number of samples between successive frames (hop)
    hop_size: usize,
    /// Analysis window; ifftshifted when `modulation` is set and
    /// pre-scaled by `1/sqrt(fft_size)` when normalization is requested.
    window: Vec<T>,
    fft_scratch_length: usize,
    /// Frames transformed per block.
    block: usize,
    modulation: bool,
}

/// In-place `ifftshift` (numpy semantics): moves the element at index `n / 2`
/// to index 0, so that the centre of an odd-length frame lands on sample 0.
pub(crate) fn ifftshift_inplace<T>(x: &mut [T]) {
    let n = x.len();
    x.rotate_left(n / 2);
}

/// Number of STFT frames produced for `input_len` samples.
///
/// Inputs shorter than `fft_size` are zero-padded to a single frame.
#[inline]
pub(crate) fn stft_frame_count(input_len: usize, fft_size: usize, hop_size: usize) -> usize {
    (input_len.max(fft_size) - fft_size) / hop_size + 1
}

/// Views a complex slice as interleaved `[re, im, re, im, ...]` reals.
#[inline]
pub(crate) fn complex_as_real_mut<T>(x: &mut [Complex<T>]) -> &mut [T] {
    // SAFETY: `Complex<T>` is `#[repr(C)] { re: T, im: T }`, so a slice of
    // `len` complex values is exactly `2 * len` contiguous `T` values with
    // the alignment of `T`.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut T, x.len() * 2) }
}

/// Checks that `into` has the expected `width x height` shape.
pub(crate) fn check_frame_shape<O>(
    into: &StftFrameMut<'_, O>,
    width: usize,
    height: usize,
) -> Result<(), MagspecError>
where
    [O]: ToOwned<Owned = Vec<O>>,
{
    if width != into.width {
        return Err(MagspecError::InvalidFrame(format!(
            "Invalid frame width, expected {} but it was {}",
            width, into.width
        )));
    }
    if height != into.height {
        return Err(MagspecError::InvalidFrame(format!(
            "Invalid frame height, expected {} but it was {}",
            height, into.height
        )));
    }
    if into.data.borrow().len() != width * height {
        return Err(MagspecError::InvalidFrame(format!(
            "Invalid frame size, expected {} but it was {}",
            width * height,
            into.data.borrow().len()
        )));
    }
    Ok(())
}

/// Windows the first frame of `src`, padding short inputs in the FFT workspace.
/// With `modulation` the window must already be ifftshifted.
#[inline]
pub(crate) fn fill_windowed_frame<T: StftSample>(
    src: &[T],
    window: &[T],
    dst: &mut [T],
    modulation: bool,
) {
    let n = dst.len();
    debug_assert_eq!(window.len(), n);
    if src.len() < n {
        dst[..src.len()].copy_from_slice(src);
        dst[src.len()..].fill(T::zero());
        if modulation {
            ifftshift_inplace(dst);
        }
        for (d, &w) in dst.iter_mut().zip(window) {
            *d *= w;
        }
    } else if modulation {
        // ifftshift: dst[i] = src[(i + n/2) % n]
        let h = n / 2;
        let (d0, d1) = dst.split_at_mut(n - h);
        let (w0, w1) = window.split_at(n - h);
        for ((d, &s), &w) in d0.iter_mut().zip(src[h..].iter()).zip(w0.iter()) {
            *d = s * w;
        }
        for ((d, &s), &w) in d1.iter_mut().zip(src[..h].iter()).zip(w1.iter()) {
            *d = s * w;
        }
    } else {
        for ((d, &s), &w) in dst.iter_mut().zip(src.iter()).zip(window.iter()) {
            *d = s * w;
        }
    }
}

/// Copies a block of `b` frames, stored frame-major in `block` with
/// `height` values each, into columns `col0..col0 + b` of the bin-major `output`.
#[inline]
pub(crate) fn write_block<S: Copy, O>(
    block: &[S],
    height: usize,
    b: usize,
    output: &mut [O],
    width: usize,
    col0: usize,
    map: impl Fn(S) -> O,
) {
    // With one frame the FFT output is already in the requested order.
    if width == 1 {
        for (dst, &value) in output.iter_mut().zip(block) {
            *dst = map(value);
        }
        return;
    }

    // Gather the same bin from four frames at a time so LLVM can vectorize
    // the magnitude calculation and store adjacent columns together.
    let frames = block[..b * height].chunks_exact(FRAME_GROUP * height);
    for (bin, row) in output.chunks_exact_mut(width).enumerate() {
        let (groups, tail) = row[col0..][..b].as_chunks_mut::<FRAME_GROUP>();
        for (dst, src) in groups.iter_mut().zip(frames.clone()) {
            *dst = std::array::from_fn(|j| map(src[j * height + bin]));
        }
        for (j, dst) in tail.iter_mut().enumerate() {
            *dst = map(frames.remainder()[j * height + bin]);
        }
    }
}

impl<T: StftSample> StftExecutorImplReal<T> {
    pub(crate) fn new(options: StftOptions) -> Result<Self, MagspecError> {
        let fft_r2c = T::make_r2c(options.len)?;
        let mut window = T::make_window(options.len, options.window);
        if options.modulation {
            ifftshift_inplace(&mut window);
        }
        if options.normalize {
            // The FFT is linear, so scaling the window scales the spectrum.
            let norm = T::one() / T::from(options.len).unwrap().sqrt();
            for w in window.iter_mut() {
                *w *= norm;
            }
        }
        let fft_scratch_length = fft_r2c.complex_scratch_length();
        let complex_length = options.len / 2 + 1;
        Ok(StftExecutorImplReal {
            fft_r2c,
            fft_size: options.len,
            hop_size: options.hop_size.max(1),
            window,
            fft_scratch_length,
            block: block_frames(complex_length * size_of::<Complex<T>>()),
            modulation: options.modulation,
        })
    }

    fn execute_mapped<O: Copy>(
        &self,
        input: &[T],
        into: &mut StftFrameMut<'_, O>,
        scratch: &mut [Complex<T>],
        map: impl Fn(Complex<T>) -> O + Copy,
    ) -> Result<(), MagspecError>
    where
        [O]: ToOwned<Owned = Vec<O>>,
    {
        let fft_size = self.fft_size;
        let complex_length = fft_size / 2 + 1;
        let required = self.scratch_size();
        if scratch.len() < required {
            return Err(MagspecError::InvalidScratchSize(scratch.len(), required));
        }
        let (fft_scratch, rest) = scratch[..required].split_at_mut(self.fft_scratch_length);
        let (block_buf, real_scratch) = rest.split_at_mut(self.block * complex_length);
        let real_work = &mut complex_as_real_mut(real_scratch)[..fft_size];

        let width = stft_frame_count(input.len(), fft_size, self.hop_size);
        check_frame_shape(into, width, complex_length)?;

        for col0 in (0..width).step_by(self.block) {
            let b = self.block.min(width - col0);
            for (j, out) in block_buf
                .chunks_exact_mut(complex_length)
                .take(b)
                .enumerate()
            {
                let start = (col0 + j) * self.hop_size;
                fill_windowed_frame(&input[start..], &self.window, real_work, self.modulation);
                self.fft_r2c
                    .execute_with_scratch(real_work, out, fft_scratch)
                    .map_err(|x| MagspecError::FftError(x.to_string()))?;
            }
            write_block(
                block_buf,
                complex_length,
                b,
                into.data.borrow_mut(),
                width,
                col0,
                map,
            );
        }
        Ok(())
    }

    #[inline]
    fn scratch_size(&self) -> usize {
        let real_scratch = self.fft_size.div_ceil(2);
        let complex_length = self.fft_size / 2 + 1;
        self.fft_scratch_length + self.block * complex_length + real_scratch
    }
}

impl<T: StftSample> StftExecutor<T> for StftExecutorImplReal<T>
where
    f64: AsPrimitive<T>,
    [T]: ToOwned<Owned = Vec<T>>,
    [Complex<T>]: ToOwned<Owned = Vec<Complex<T>>>,
{
    fn new_complex_frame(
        &self,
        input_len: usize,
    ) -> Result<StftFrameMut<'_, Complex<T>>, MagspecError> {
        let complex_length = self.fft_size / 2 + 1;
        let width = stft_frame_count(input_len, self.fft_size, self.hop_size);
        let output = try_vec![Complex::<T>::zero(); width * complex_length];
        Ok(StftFrameMut {
            data: BufferStoreMut::Owned(output),
            width,
            height: complex_length,
        })
    }

    fn new_frame(&self, input_len: usize) -> Result<StftFrameMut<'_, T>, MagspecError> {
        let complex_length = self.fft_size / 2 + 1;
        let width = stft_frame_count(input_len, self.fft_size, self.hop_size);
        let output = try_vec![T::zero(); width * complex_length];
        Ok(StftFrameMut {
            data: BufferStoreMut::Owned(output),
            width,
            height: complex_length,
        })
    }

    fn execute(&self, input: &[T]) -> Result<StftFrameMut<'_, Complex<T>>, MagspecError> {
        let mut scratch = try_vec![Complex::zero(); self.forward_scratch_size()];
        let mut frame = self.new_complex_frame(input.len())?;
        self.execute_with_scratch(input, &mut frame, &mut scratch)?;
        Ok(frame)
    }

    fn execute_with_scratch(
        &self,
        input: &[T],
        into: &mut StftFrameMut<'_, Complex<T>>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), MagspecError> {
        self.execute_mapped(input, into, scratch, |q| q)
    }

    fn execute_magnitude(&self, input: &[T]) -> Result<StftFrameMut<'_, T>, MagspecError> {
        let mut scratch = try_vec![Complex::zero(); self.forward_scratch_size()];
        let mut frame = self.new_frame(input.len())?;
        self.execute_magnitude_with_scratch(input, &mut frame, &mut scratch)?;
        Ok(frame)
    }

    fn execute_magnitude_with_scratch(
        &self,
        input: &[T],
        into: &mut StftFrameMut<'_, T>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), MagspecError> {
        self.execute_mapped(input, into, scratch, |q| {
            fmla(q.re, q.re, q.im * q.im).sqrt()
        })
    }

    #[inline]
    fn forward_scratch_size(&self) -> usize {
        self.scratch_size()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ifft_shift() {
        let mut even = [0, 1, 2, 3, 4, 5];
        ifftshift_inplace(&mut even);
        assert_eq!(even, [3, 4, 5, 0, 1, 2]);
        let mut odd = [0, 1, 2, 3, 4];
        ifftshift_inplace(&mut odd);
        assert_eq!(odd, [2, 3, 4, 0, 1]);
    }

    #[test]
    fn test_frame_count() {
        assert_eq!(stft_frame_count(10, 64, 16), 1);
        assert_eq!(stft_frame_count(64, 64, 16), 1);
        assert_eq!(stft_frame_count(80, 64, 16), 2);
        assert_eq!(stft_frame_count(95, 64, 16), 2);
    }
}
