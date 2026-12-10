/*
 * // Copyright (c) Radzivon Bartoshyk 4/2026. All rights reserved.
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
use crate::stft::{
    block_frames, check_frame_shape, complex_as_real_mut, fill_windowed_frame, ifftshift_inplace,
    pad_input, stft_frame_count, write_block,
};
use crate::{BufferStoreMut, MagspecError, StftFrameMut, StftOptions, StftSample};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use quefrency::Cepstrum;

/// Executor trait for computing the Short-Time Cepstrogram.
///
/// The cepstrogram is the time-varying extension of the cepstrum:
/// for each analysis frame it computes `IFFT(ln(|STFT(x)|²))` (twice the
/// usual real cepstrum `IFFT(ln|STFT(x)|)`), producing
/// a 2D representation whose Y-axis is **quefrency** (the cepstral analogue
/// of frequency, measured in samples or seconds) and whose X-axis is time.
pub trait CepstrogramExecutor<T>
where
    [T]: ToOwned<Owned = Vec<T>>,
    [Complex<T>]: ToOwned<Owned = Vec<Complex<T>>>,
{
    /// Allocates a real-valued output frame sized for the given input length.
    fn new_frame(&self, input_len: usize) -> Result<StftFrameMut<'_, T>, MagspecError>;
    /// Computes the cepstrogram of the input signal.
    fn execute(&self, input: &[T]) -> Result<StftFrameMut<'_, T>, MagspecError>;
    /// Computes the cepstrogram using a preallocated output frame and scratch buffer.
    fn execute_with_scratch(
        &self,
        input: &[T],
        into: &mut StftFrameMut<'_, T>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), MagspecError>;
    /// Returns the minimum scratch buffer size in complex elements required
    /// by [`execute_with_scratch`].
    fn forward_scratch_size(&self) -> usize;
    /// Returns the number of quefrency bins in the output frame.
    fn output_height(&self) -> usize;
    /// Returns the number of time frames in the output for a given input length.
    fn output_width(&self, input_length: usize) -> usize;
}

pub(crate) struct CepstrogramImpl<T> {
    quefrency: Cepstrum<T>,
    /// FFT / window size (must match engine size)
    fft_size: usize,
    /// Number of samples between successive frames (hop)
    hop_size: usize,
    /// Analysis window (ifftshifted when `modulation` is set)
    window: Vec<T>,
    fft_scratch_length: usize,
    /// Frames transformed per block.
    block: usize,
    modulation: bool,
}

impl<T: StftSample> CepstrogramImpl<T> {
    pub(crate) fn new(options: StftOptions) -> Result<Self, MagspecError> {
        let cepstrum = T::make_cepstrum(options.len, options.normalize)?;
        let mut window = T::make_window(options.len, options.window);
        if options.modulation {
            ifftshift_inplace(&mut window);
        }
        let fft_scratch_length = cepstrum.scratch_size();
        let height = options.len / 2 + 1;
        Ok(CepstrogramImpl {
            quefrency: cepstrum,
            fft_size: options.len,
            hop_size: options.hop_size.max(1),
            window,
            fft_scratch_length,
            block: block_frames(height * size_of::<T>()),
            modulation: options.modulation,
        })
    }

    /// Complex elements holding `block` frames of `height` reals.
    #[inline]
    fn block_scratch_len(&self) -> usize {
        (self.block * (self.fft_size / 2 + 1)).div_ceil(2)
    }
}

impl<T: StftSample> CepstrogramExecutor<T> for CepstrogramImpl<T>
where
    f64: AsPrimitive<T>,
    [T]: ToOwned<Owned = Vec<T>>,
    [Complex<T>]: ToOwned<Owned = Vec<Complex<T>>>,
{
    fn new_frame(&self, input_len: usize) -> Result<StftFrameMut<'_, T>, MagspecError> {
        let fft_size = self.fft_size / 2 + 1;
        let width = stft_frame_count(input_len, self.fft_size, self.hop_size);
        let output = try_vec![T::zero(); width * fft_size];
        Ok(StftFrameMut {
            data: BufferStoreMut::Owned(output),
            width,
            height: fft_size,
        })
    }

    fn execute(&self, input: &[T]) -> Result<StftFrameMut<'_, T>, MagspecError> {
        let mut scratch = try_vec![Complex::<T>::zero(); self.forward_scratch_size()];
        let mut frame = self.new_frame(input.len())?;
        self.execute_with_scratch(input, &mut frame, &mut scratch)?;
        Ok(frame)
    }

    fn execute_with_scratch(
        &self,
        r_input: &[T],
        into: &mut StftFrameMut<'_, T>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), MagspecError> {
        let fft_size = self.fft_size;
        let height = fft_size / 2 + 1;
        let required = self.forward_scratch_size();
        if scratch.len() < required {
            return Err(MagspecError::InvalidScratchSize(scratch.len(), required));
        }
        let (fft_scratch, rest) = scratch[..required].split_at_mut(self.fft_scratch_length);
        let (block_c, real_c) = rest.split_at_mut(self.block_scratch_len());
        let block_buf = &mut complex_as_real_mut(block_c)[..self.block * height];
        let real_work = &mut complex_as_real_mut(real_c)[..fft_size];

        let input = pad_input(r_input, fft_size)?;
        let width = stft_frame_count(input.len(), fft_size, self.hop_size);
        check_frame_shape(into, width, height)?;

        for col0 in (0..width).step_by(self.block) {
            let b = self.block.min(width - col0);
            for (j, out) in block_buf.chunks_exact_mut(height).take(b).enumerate() {
                let start = (col0 + j) * self.hop_size;
                fill_windowed_frame(
                    &input[start..start + fft_size],
                    &self.window,
                    real_work,
                    self.modulation,
                );
                self.quefrency
                    .execute_with_scratch(real_work, fft_scratch)
                    .map_err(|x| MagspecError::FftError(x.to_string()))?;
                out.copy_from_slice(&real_work[..height]);
            }
            write_block(
                block_buf,
                height,
                b,
                into.data.borrow_mut(),
                width,
                col0,
                |v| v,
            );
        }
        Ok(())
    }

    #[inline]
    fn forward_scratch_size(&self) -> usize {
        self.fft_scratch_length + self.block_scratch_len() + self.fft_size.div_ceil(2)
    }

    fn output_height(&self) -> usize {
        self.fft_size / 2 + 1
    }

    fn output_width(&self, input_length: usize) -> usize {
        stft_frame_count(input_length, self.fft_size, self.hop_size)
    }
}
