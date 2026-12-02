//! Sixel encoding for outer terminals that do not support Kitty graphics.
//!
//! Pane applications keep speaking the Kitty graphics protocol to Herdr. When
//! the host terminal only understands Sixel (for example Windows Terminal), the
//! client decodes the already-delivered image bytes here, resamples the visible
//! crop to the host terminal's Sixel cell grid, quantizes the result to a
//! palette, and emits a standard Sixel DCS.
//!
//! Windows Terminal maps Sixel pixels onto a fixed 10x20 (or 9x20) cell grid and
//! scrolls the buffer when a band crosses the bottom margin. Callers therefore
//! size images from the cell size the host reports for `CSI 16 t`, and this
//! module rounds the image height down to a whole Sixel band so a placement can
//! never push the host past the row it was positioned on.
//!
//! Cost: encoding runs on the client render path and is only cached per
//! unchanged placement. An image that changes every frame (animation, or a
//! scroll that moves its crop) pays decode, resample, quantize, and emit each
//! frame, and a moved placement forces one full text repaint so the host erases
//! the old pixels. Static images cost only the palette cache lookup.

use std::collections::HashMap;
use std::io::Write as _;

use crate::protocol::SurfaceGraphicsFormat;
use ratatui::layout::Rect;

/// Upper bound for decoded source pixels. Real terminal images are far below
/// this; the limit only prevents a malicious or corrupt upload from allocating
/// unbounded memory.
const MAX_SOURCE_PIXELS: u64 = 64 * 1024 * 1024;
/// Upper bound for the resampled image. A large pane at a large cell size stays
/// well below this.
const MAX_TARGET_PIXELS: u64 = 32 * 1024 * 1024;
/// Sixel index reserved for transparent pixels.
const TRANSPARENT_INDEX: u8 = 255;
const MAX_OPAQUE_COLORS: usize = TRANSPARENT_INDEX as usize;
/// Coarsen the colour histogram above this many distinct colours so a large
/// photograph cannot allocate one hash entry (and one palette box) per pixel.
const MAX_HISTOGRAM_COLORS: usize = 64 * 1024;
/// Bound the per-image exact colour lookup. The coarse LUT still resolves every
/// pixel, so dropping entries only trades a little accuracy for bounded memory.
const MAX_EXACT_COLORS: usize = 64 * 1024;
const ALPHA_THRESHOLD: u8 = 128;
const LUT_BITS: u32 = 5;
const LUT_SIZE: usize = 1 << (3 * LUT_BITS);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SourceRect {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

pub(crate) struct Source<'a> {
    pub(crate) format: SurfaceGraphicsFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) data: &'a [u8],
}

/// Encodes `source` cropped to `crop` and resampled to fill `target_width` by
/// `target_height` pixels.
///
/// `target_height` is rounded down to a whole number of Sixel bands.
pub(crate) fn encode(
    source: Source<'_>,
    crop: SourceRect,
    target_width: u32,
    target_height: u32,
) -> Option<Vec<u8>> {
    if target_width == 0 || target_height == 0 {
        return None;
    }
    // A Sixel band is six pixels. Rounding down guarantees the last band stays
    // inside the cell rows the placement owns.
    let target_height = (target_height / 6 * 6).max(6);
    if u64::from(target_width) * u64::from(target_height) > MAX_TARGET_PIXELS {
        return None;
    }
    let (rgba, source_width, source_height) = decode_to_rgba(source)?;
    let scaled = crop_and_scale(
        &rgba,
        source_width,
        source_height,
        crop,
        target_width,
        target_height,
    )?;
    let quantized = quantize(&scaled, target_width, target_height)?;
    Some(emit_sixel(
        &quantized.indices,
        &quantized.palette,
        target_width,
        target_height,
    ))
}

fn decode_to_rgba(source: Source<'_>) -> Option<(Vec<u8>, u32, u32)> {
    let pixels = u64::from(source.width) * u64::from(source.height);
    if source.width == 0 || source.height == 0 || pixels > MAX_SOURCE_PIXELS {
        return None;
    }
    match source.format {
        SurfaceGraphicsFormat::Rgb => {
            let needed = usize::try_from(pixels.checked_mul(3)?).ok()?;
            if source.data.len() < needed {
                return None;
            }
            let mut rgba = Vec::with_capacity(usize::try_from(pixels.checked_mul(4)?).ok()?);
            for chunk in source.data[..needed].chunks_exact(3) {
                rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            Some((rgba, source.width, source.height))
        }
        SurfaceGraphicsFormat::Rgba => {
            let needed = usize::try_from(pixels.checked_mul(4)?).ok()?;
            if source.data.len() < needed {
                return None;
            }
            Some((source.data[..needed].to_vec(), source.width, source.height))
        }
        SurfaceGraphicsFormat::Png => decode_png(source.data),
    }
}

fn decode_png(data: &[u8]) -> Option<(Vec<u8>, u32, u32)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    // Reject dimensions before reserving the decoded buffer.
    let (width, height) = (reader.info().width, reader.info().height);
    let pixels = u64::from(width) * u64::from(height);
    if width == 0 || height == 0 || pixels > MAX_SOURCE_PIXELS {
        return None;
    }
    let mut buffer = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buffer).ok()?;
    if info.width != width || info.height != height {
        return None;
    }
    let expected = usize::try_from(pixels.checked_mul(4)?).ok()?;
    let mut rgba = Vec::with_capacity(expected);
    match info.color_type {
        png::ColorType::Grayscale => {
            for value in &buffer[..usize::try_from(pixels).ok()?] {
                rgba.extend_from_slice(&[*value, *value, *value, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for chunk in buffer[..usize::try_from(pixels.checked_mul(2)?).ok()?].chunks_exact(2) {
                rgba.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
        }
        png::ColorType::Rgb => {
            for chunk in buffer[..usize::try_from(pixels.checked_mul(3)?).ok()?].chunks_exact(3) {
                rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
        }
        png::ColorType::Rgba => {
            rgba.extend_from_slice(&buffer[..expected]);
        }
        png::ColorType::Indexed => return None,
    }
    Some((rgba, info.width, info.height))
}

fn crop_and_scale(
    rgba: &[u8],
    source_width: u32,
    source_height: u32,
    crop: SourceRect,
    target_width: u32,
    target_height: u32,
) -> Option<Vec<u8>> {
    let x = crop.x.min(source_width.saturating_sub(1));
    let y = crop.y.min(source_height.saturating_sub(1));
    let width = crop.width.min(source_width - x).max(1);
    let height = crop.height.min(source_height - y).max(1);
    let stride = source_width as usize * 4;
    let target_stride = target_width as usize * 4;
    let mut out = vec![0u8; target_stride * target_height as usize];
    for ty in 0..target_height {
        let sy0 = y + scale_edge(ty, height, target_height);
        let sy1 = (y + scale_edge(ty + 1, height, target_height)).max(sy0 + 1);
        let sy1 = sy1.min(y + height);
        for tx in 0..target_width {
            let sx0 = x + scale_edge(tx, width, target_width);
            let sx1 = (x + scale_edge(tx + 1, width, target_width)).max(sx0 + 1);
            let sx1 = sx1.min(x + width);
            let mut alpha_sum = 0u64;
            let mut red_sum = 0u64;
            let mut green_sum = 0u64;
            let mut blue_sum = 0u64;
            let mut samples = 0u64;
            for sy in sy0..sy1 {
                let row = sy as usize * stride;
                for sx in sx0..sx1 {
                    let pixel = row + sx as usize * 4;
                    let alpha = u64::from(rgba[pixel + 3]);
                    alpha_sum += alpha;
                    red_sum += u64::from(rgba[pixel]) * alpha;
                    green_sum += u64::from(rgba[pixel + 1]) * alpha;
                    blue_sum += u64::from(rgba[pixel + 2]) * alpha;
                    samples += 1;
                }
            }
            let target = ty as usize * target_stride + tx as usize * 4;
            if samples == 0 || alpha_sum == 0 {
                out[target..target + 4].copy_from_slice(&[0, 0, 0, 0]);
            } else {
                out[target] = (red_sum / alpha_sum) as u8;
                out[target + 1] = (green_sum / alpha_sum) as u8;
                out[target + 2] = (blue_sum / alpha_sum) as u8;
                out[target + 3] = (alpha_sum / samples) as u8;
            }
        }
    }
    Some(out)
}

fn scale_edge(index: u32, source: u32, target: u32) -> u32 {
    ((u64::from(index) * u64::from(source)) / u64::from(target.max(1))) as u32
}

struct Quantized {
    palette: Vec<[u8; 3]>,
    indices: Vec<u8>,
}

fn quantize(rgba: &[u8], width: u32, target_height: u32) -> Option<Quantized> {
    let mut histogram = build_histogram(rgba, false);
    if histogram.len() > MAX_HISTOGRAM_COLORS {
        histogram = build_histogram(rgba, true);
    }
    if histogram.is_empty() {
        return None;
    }

    let mut palette = build_palette(&histogram);
    if palette.is_empty() {
        return None;
    }
    palette.truncate(MAX_OPAQUE_COLORS);

    // A palette that already contains every source colour maps exactly, which
    // preserves UI colours that share a coarse lookup cell. Larger palettes use
    // the lookup table and keep a bounded exact-colour cache.
    let exact_palette = palette.len() == histogram.len();
    let mut exact = if exact_palette {
        palette
            .iter()
            .enumerate()
            .map(|(index, color)| {
                (
                    (u32::from(color[0]) << 16) | (u32::from(color[1]) << 8) | u32::from(color[2]),
                    index as u8,
                )
            })
            .collect::<HashMap<_, _>>()
    } else {
        HashMap::new()
    };
    let lut = (!exact_palette).then(|| build_lookup(&palette));

    let mut indices = vec![TRANSPARENT_INDEX; width as usize * target_height as usize];
    for (index, pixel) in rgba.chunks_exact(4).enumerate() {
        if pixel[3] < ALPHA_THRESHOLD {
            continue;
        }
        let color = (u32::from(pixel[0]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[2]);
        let mapped = if let Some(found) = exact.get(&color) {
            *found
        } else {
            let found = lut
                .as_ref()
                .map(|lut| lut[lookup_index(pixel[0], pixel[1], pixel[2])])
                .unwrap_or(0);
            if lut.is_some() && exact.len() < MAX_EXACT_COLORS {
                exact.insert(color, found);
            }
            found
        };
        indices[index] = mapped;
    }
    Some(Quantized { palette, indices })
}

fn build_histogram(rgba: &[u8], coarse: bool) -> HashMap<u32, u32> {
    let mut histogram = HashMap::<u32, u32>::new();
    for pixel in rgba.chunks_exact(4) {
        if pixel[3] < ALPHA_THRESHOLD {
            continue;
        }
        let color = if coarse {
            let index = lookup_index(pixel[0], pixel[1], pixel[2]);
            let cell = 1u32 << (8 - LUT_BITS);
            let red = (((index >> (2 * LUT_BITS)) & ((1 << LUT_BITS) - 1)) as u32 * cell + cell / 2)
                as u8;
            let green =
                (((index >> LUT_BITS) & ((1 << LUT_BITS) - 1)) as u32 * cell + cell / 2) as u8;
            let blue = ((index & ((1 << LUT_BITS) - 1)) as u32 * cell + cell / 2) as u8;
            (u32::from(red) << 16) | (u32::from(green) << 8) | u32::from(blue)
        } else {
            (u32::from(pixel[0]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[2])
        };
        *histogram.entry(color).or_insert(0) += 1;
    }
    histogram
}

fn build_palette(histogram: &HashMap<u32, u32>) -> Vec<[u8; 3]> {
    if histogram.len() <= MAX_OPAQUE_COLORS {
        let mut colors = histogram
            .iter()
            .map(|(color, count)| (*count, *color))
            .collect::<Vec<_>>();
        colors.sort_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
        return colors
            .into_iter()
            .map(|(_, color)| rgb_bytes(color))
            .collect();
    }

    let mut entries = histogram
        .iter()
        .map(|(color, count)| {
            let [red, green, blue] = rgb_bytes(*color);
            (red, green, blue, *count)
        })
        .collect::<Vec<_>>();
    entries.sort_unstable();
    let mut boxes = vec![entries];
    while boxes.len() < MAX_OPAQUE_COLORS {
        let Some((position, channel)) = boxes
            .iter()
            .enumerate()
            .filter(|(_, entries)| entries.len() > 1)
            .map(|(index, entries)| (index, longest_channel(entries)))
            .max_by_key(|(index, channel)| {
                let range = channel_range(&boxes[*index], *channel);
                (
                    range,
                    boxes[*index].iter().map(|entry| entry.3).sum::<u32>(),
                )
            })
        else {
            break;
        };
        let mut entries = boxes.swap_remove(position);
        entries.sort_by_key(|entry| channel_value(entry, channel));
        let total: u64 = entries.iter().map(|entry| u64::from(entry.3)).sum();
        let mut seen = 0u64;
        let split = entries
            .iter()
            .position(|entry| {
                seen += u64::from(entry.3);
                seen >= total / 2 && entries.len() > 1
            })
            .unwrap_or(entries.len() - 1)
            .clamp(1, entries.len() - 1);
        let upper = entries.split_off(split);
        boxes.push(entries);
        boxes.push(upper);
    }
    boxes
        .into_iter()
        .filter_map(|entries| palette_entry(&entries))
        .collect()
}

fn palette_entry(entries: &[(u8, u8, u8, u32)]) -> Option<[u8; 3]> {
    let total: u64 = entries.iter().map(|entry| u64::from(entry.3)).sum();
    if total == 0 {
        return None;
    }
    let mut red = 0u64;
    let mut green = 0u64;
    let mut blue = 0u64;
    for entry in entries {
        let weight = u64::from(entry.3);
        red += u64::from(entry.0) * weight;
        green += u64::from(entry.1) * weight;
        blue += u64::from(entry.2) * weight;
    }
    Some([
        (red / total) as u8,
        (green / total) as u8,
        (blue / total) as u8,
    ])
}

fn longest_channel(entries: &[(u8, u8, u8, u32)]) -> usize {
    (0..3)
        .max_by_key(|channel| channel_range(entries, *channel))
        .unwrap_or(0)
}

fn channel_range(entries: &[(u8, u8, u8, u32)], channel: usize) -> u8 {
    let mut min = u8::MAX;
    let mut max = 0u8;
    for entry in entries {
        let value = channel_value(entry, channel);
        min = min.min(value);
        max = max.max(value);
    }
    max.saturating_sub(min)
}

fn channel_value(entry: &(u8, u8, u8, u32), channel: usize) -> u8 {
    match channel {
        0 => entry.0,
        1 => entry.1,
        _ => entry.2,
    }
}

fn rgb_bytes(color: u32) -> [u8; 3] {
    [(color >> 16) as u8, (color >> 8) as u8, color as u8]
}

fn lookup_index(red: u8, green: u8, blue: u8) -> usize {
    let shift = 8 - LUT_BITS;
    (((red >> shift) as usize) << (2 * LUT_BITS))
        | (((green >> shift) as usize) << LUT_BITS)
        | ((blue >> shift) as usize)
}

fn build_lookup(palette: &[[u8; 3]]) -> Vec<u8> {
    let mut lut = vec![0u8; LUT_SIZE];
    let cell = 1u32 << (8 - LUT_BITS);
    for (index, slot) in lut.iter_mut().enumerate() {
        let red =
            (((index >> (2 * LUT_BITS)) & ((1 << LUT_BITS) - 1)) as u32 * cell + cell / 2) as u8;
        let green = (((index >> LUT_BITS) & ((1 << LUT_BITS) - 1)) as u32 * cell + cell / 2) as u8;
        let blue = ((index & ((1 << LUT_BITS) - 1)) as u32 * cell + cell / 2) as u8;
        let mut best = 0usize;
        let mut best_distance = u32::MAX;
        for (candidate, color) in palette.iter().enumerate() {
            let distance = squared_distance(red, green, blue, color[0], color[1], color[2]);
            if distance < best_distance {
                best_distance = distance;
                best = candidate;
            }
        }
        *slot = best as u8;
    }
    lut
}

fn squared_distance(
    red: u8,
    green: u8,
    blue: u8,
    other_red: u8,
    other_green: u8,
    other_blue: u8,
) -> u32 {
    let red = i32::from(red) - i32::from(other_red);
    let green = i32::from(green) - i32::from(other_green);
    let blue = i32::from(blue) - i32::from(other_blue);
    (red * red + green * green + blue * blue) as u32
}

fn emit_sixel(indices: &[u8], palette: &[[u8; 3]], width: u32, height: u32) -> Vec<u8> {
    let transparent = indices.contains(&TRANSPARENT_INDEX);
    let mut out = Vec::with_capacity(width as usize * height as usize / 4 + 256);
    let _ = write!(
        out,
        "\x1bP0;{};0q\"1;1;{};{}",
        if transparent { 1 } else { 0 },
        width,
        height
    );
    for (index, color) in palette.iter().enumerate() {
        let _ = write!(
            out,
            "#{};2;{};{};{}",
            index,
            percent(color[0]),
            percent(color[1]),
            percent(color[2])
        );
    }

    let width_usize = width as usize;
    let mut band_columns = vec![Vec::<(u32, u8)>::new(); 256];
    let mut used = Vec::<u8>::new();
    let mut band_start = 0u32;
    while band_start < height {
        for list in band_columns.iter_mut() {
            list.clear();
        }
        used.clear();
        for x in 0..width_usize {
            for row in 0..6u32 {
                let y = band_start + row;
                if y >= height {
                    break;
                }
                let index = indices[y as usize * width_usize + x];
                if index == TRANSPARENT_INDEX {
                    continue;
                }
                let list = &mut band_columns[index as usize];
                if list.is_empty() {
                    used.push(index);
                }
                if let Some((last_x, mask)) = list.last_mut() {
                    if *last_x == x as u32 {
                        *mask |= 1 << row;
                        continue;
                    }
                }
                list.push((x as u32, 1 << row));
            }
        }

        let mut first = true;
        for index in &used {
            if !first {
                out.push(b'$');
            }
            first = false;
            let _ = write!(out, "#{index}");
            let mut cursor = 0u32;
            let mut run_char = None;
            let mut run_length = 0usize;
            let mut push = |out: &mut Vec<u8>, ch: u8| {
                if run_char == Some(ch) {
                    run_length += 1;
                } else {
                    flush_run(out, run_char, run_length);
                    run_char = Some(ch);
                    run_length = 1;
                }
            };
            for (x, mask) in &band_columns[*index as usize] {
                if *x > cursor {
                    for _ in cursor..*x {
                        push(&mut out, b'?');
                    }
                }
                push(&mut out, b'?' + *mask);
                cursor = *x + 1;
            }
            flush_run(&mut out, run_char, run_length);
        }
        band_start += 6;
        if band_start < height {
            out.push(b'-');
        }
    }
    out.extend_from_slice(b"\x1b\\");
    out
}

fn flush_run(out: &mut Vec<u8>, character: Option<u8>, length: usize) {
    let Some(character) = character else {
        return;
    };
    if length >= 4 {
        let _ = write!(out, "!{length}");
        out.push(character);
    } else {
        out.extend(std::iter::repeat_n(character, length));
    }
}

fn percent(value: u8) -> u8 {
    ((u16::from(value) * 100 + 127) / 255) as u8
}

/// Encoded Sixel bodies kept across frames so a static image is not re-encoded
/// on every UI update. Re-emission of the bytes themselves is still required
/// whenever the host erased the image by repainting its cells.
const MAX_CACHE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CacheKey {
    id: u64,
    fingerprint: u64,
    /// Encoded pixel size, so a host cell-size change cannot reuse old bytes.
    target: (u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Track {
    rect: Rect,
    signature: u64,
    z: i32,
    /// Sixel pixel size, so a host cell-size change redraws the image.
    target: (u32, u32),
}

impl Track {
    fn of(placement: &crate::kitty_graphics::SixelPlacement) -> Self {
        Self {
            rect: placement.rect,
            signature: placement.data_fingerprint,
            z: placement.z,
            target: (placement.target_width, placement.target_height),
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct RenderCache {
    tracks: std::collections::HashMap<u64, Track>,
    encoded: std::collections::HashMap<CacheKey, (std::sync::Arc<Vec<u8>>, u64)>,
    bytes: usize,
    generation: u64,
    had_visible: bool,
}

impl RenderCache {
    /// Whether the host may still show a Sixel image that this frame no longer
    /// describes, or an image whose position or pixels changed. Callers use
    /// this to force one full text repaint, which also erases the stale image.
    pub(crate) fn needs_clear(&self, placements: &[crate::kitty_graphics::SixelPlacement]) -> bool {
        if placements.is_empty() {
            return self.had_visible;
        }
        for placement in placements {
            match self.tracks.get(&placement.id) {
                Some(track) if *track == Track::of(placement) => {}
                Some(_) => return true,
                None => {}
            }
        }
        self.tracks
            .keys()
            .any(|id| !placements.iter().any(|placement| placement.id == *id))
    }

    pub(crate) fn intersects_rows(&self, rows: &[u16]) -> bool {
        self.tracks.values().any(|track| {
            rows.iter().any(|row| {
                *row >= track.rect.y && *row < track.rect.y.saturating_add(track.rect.height)
            })
        })
    }

    pub(crate) fn reset(&mut self) {
        self.tracks.clear();
        self.encoded.clear();
        self.bytes = 0;
        self.had_visible = false;
    }

    /// Returns the Sixel bytes to append to this frame's graphics output.
    ///
    /// `full` is true for a full text repaint, which erased every host image.
    /// `changed` lists the repainted row ranges for a partial frame.
    pub(crate) fn render(
        &mut self,
        placements: &[crate::kitty_graphics::SixelPlacement],
        full: bool,
        changed: Option<&[(u16, u16)]>,
    ) -> Vec<u8> {
        self.generation = self.generation.wrapping_add(1);
        let mut ordered = placements.iter().collect::<Vec<_>>();
        ordered.sort_by_key(|placement| (placement.z, placement.id));

        let previous = self.tracks.clone();
        let mut output = Vec::new();
        for placement in &ordered {
            let repainted = if full {
                true
            } else {
                changed.is_none_or(|ranges| {
                    ranges.iter().any(|(start, end)| {
                        placement.rect.y <= *end
                            && *start
                                < placement
                                    .rect
                                    .y
                                    .saturating_add(placement.rect.height.max(1))
                    })
                })
            };
            let changed_here = previous.get(&placement.id) != Some(&Track::of(placement));
            if !repainted && !changed_here {
                continue;
            }
            let Some(bytes) = self.encode(placement) else {
                continue;
            };
            let _ = write!(
                output,
                "\x1b[{};{}H",
                placement.rect.y.saturating_add(1),
                placement.rect.x.saturating_add(1)
            );
            output.extend_from_slice(&bytes);
        }

        self.tracks = ordered
            .iter()
            .map(|placement| (placement.id, Track::of(placement)))
            .collect();
        self.had_visible = !placements.is_empty();
        output
    }

    fn encode(
        &mut self,
        placement: &crate::kitty_graphics::SixelPlacement,
    ) -> Option<std::sync::Arc<Vec<u8>>> {
        let key = CacheKey {
            id: placement.id,
            fingerprint: placement.data_fingerprint,
            target: (placement.target_width, placement.target_height),
        };
        if let Some((bytes, used)) = self.encoded.get_mut(&key) {
            *used = self.generation;
            return Some(std::sync::Arc::clone(bytes));
        }
        let encoded = encode(
            Source {
                format: placement.format,
                width: placement.image_width,
                height: placement.image_height,
                data: &placement.data,
            },
            SourceRect {
                x: placement.source_x,
                y: placement.source_y,
                width: placement.source_width,
                height: placement.source_height,
            },
            placement.target_width,
            placement.target_height,
        )?;
        let encoded = std::sync::Arc::new(encoded);
        self.bytes = self.bytes.saturating_add(encoded.len());
        self.encoded
            .insert(key, (std::sync::Arc::clone(&encoded), self.generation));
        if self.bytes > MAX_CACHE_BYTES {
            self.evict();
        }
        Some(encoded)
    }

    fn evict(&mut self) {
        let generation = self.generation;
        let stale = self
            .encoded
            .iter()
            .filter(|(_, (_, used))| generation.saturating_sub(*used) > 1)
            .map(|(key, (bytes, _))| (*key, bytes.len()))
            .collect::<Vec<_>>();
        for (key, len) in stale {
            self.encoded.remove(&key);
            self.bytes = self.bytes.saturating_sub(len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        rgba.iter()
            .copied()
            .cycle()
            .take(width as usize * height as usize * 4)
            .collect()
    }

    #[test]
    fn opaque_single_color_uses_one_band_and_raster_attributes() {
        let data = solid(2, 6, [255, 0, 0, 255]);
        let encoded = encode(
            Source {
                format: SurfaceGraphicsFormat::Rgba,
                width: 2,
                height: 6,
                data: &data,
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 2,
                height: 6,
            },
            2,
            6,
        )
        .expect("encoded");

        let text = String::from_utf8(encoded).expect("ascii sixel");
        assert!(text.starts_with("\x1bP0;0;0q\"1;1;2;6#0;2;100;0;0#0"));
        assert!(text.ends_with("\x1b\\"));
        assert!(text.contains("#0~~"), "two columns: {text:?}");
    }

    #[test]
    fn transparent_pixels_switch_to_transparent_background_and_leave_gaps() {
        let mut data = solid(4, 6, [0, 255, 0, 255]);
        for row in 0..6 {
            for column in 1..3 {
                let offset = (row * 4 + column) * 4;
                data[offset + 3] = 0;
            }
        }
        let encoded = encode(
            Source {
                format: SurfaceGraphicsFormat::Rgba,
                width: 4,
                height: 6,
                data: &data,
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 4,
                height: 6,
            },
            4,
            6,
        )
        .expect("encoded");

        let text = String::from_utf8(encoded).expect("ascii sixel");
        assert!(text.starts_with("\x1bP0;1;0q"));
        assert!(text.contains("~??~"), "transparent gap: {text:?}");
    }

    #[test]
    fn image_height_rounds_down_to_a_whole_band() {
        let data = solid(1, 1, [1, 2, 3, 255]);
        let encoded = encode(
            Source {
                format: SurfaceGraphicsFormat::Rgba,
                width: 1,
                height: 1,
                data: &data,
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            10,
            20,
        )
        .expect("encoded");
        let text = String::from_utf8(encoded).expect("ascii sixel");
        // 20 host pixels become 18: three whole bands.
        assert!(text.contains("\"1;1;10;18"), "{text:?}");
    }

    #[test]
    fn crop_is_resampled_to_the_target_grid() {
        let mut data = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let offset = (y * 4 + x) * 4;
                data[offset] = if x < 2 { 255 } else { 0 };
                data[offset + 3] = 255;
            }
        }
        let encoded = encode(
            Source {
                format: SurfaceGraphicsFormat::Rgba,
                width: 4,
                height: 4,
                data: &data,
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 2,
                height: 4,
            },
            2,
            6,
        )
        .expect("encoded");
        let text = String::from_utf8(encoded).expect("ascii sixel");
        assert!(text.contains("#0;2;100;0;0"), "{text:?}");
    }

    #[test]
    fn more_than_255_colors_are_quantized() {
        let width = 16;
        let height = 16;
        let mut data = Vec::new();
        for y in 0..height {
            for x in 0..width {
                data.extend_from_slice(&[(x * 16) as u8, (y * 16) as u8, 128, 255]);
            }
        }
        let encoded = encode(
            Source {
                format: SurfaceGraphicsFormat::Rgba,
                width,
                height,
                data: &data,
            },
            SourceRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            width,
            height,
        )
        .expect("encoded");
        let text = String::from_utf8(encoded).expect("ascii sixel");
        let palette_entries = text.matches(";2;").count();
        assert!(palette_entries <= MAX_OPAQUE_COLORS, "{palette_entries}");
        assert!(palette_entries > 1);
    }

    #[test]
    fn fully_transparent_images_are_skipped() {
        let data = solid(2, 6, [0, 0, 0, 0]);
        assert!(encode(
            Source {
                format: SurfaceGraphicsFormat::Rgba,
                width: 2,
                height: 6,
                data: &data,
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 2,
                height: 6,
            },
            2,
            6,
        )
        .is_none());
    }

    #[test]
    fn rgb_sources_are_expanded() {
        let data = [255u8, 0, 0].repeat(4);
        let encoded = encode(
            Source {
                format: SurfaceGraphicsFormat::Rgb,
                width: 2,
                height: 2,
                data: &data,
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            },
            2,
            6,
        )
        .expect("encoded");
        assert!(String::from_utf8_lossy(&encoded).contains("#0;2;100;0;0"));
    }

    #[test]
    fn png_sources_are_decoded() {
        let mut png_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png_bytes, 2, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("png header");
            writer
                .write_image_data(&[0, 0, 255, 255].repeat(4))
                .expect("png data");
        }
        let encoded = encode(
            Source {
                format: SurfaceGraphicsFormat::Png,
                width: 2,
                height: 2,
                data: &png_bytes,
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            },
            2,
            6,
        )
        .expect("encoded");
        assert!(String::from_utf8_lossy(&encoded).contains("#0;2;0;0;100"));
    }

    #[test]
    fn malformed_input_is_rejected() {
        assert!(encode(
            Source {
                format: SurfaceGraphicsFormat::Rgba,
                width: 4,
                height: 4,
                data: &[1, 2, 3],
            },
            SourceRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            4,
            6,
        )
        .is_none());
    }

    #[test]
    fn runs_shorter_than_four_stay_literal() {
        let mut out = Vec::new();
        flush_run(&mut out, Some(b'~'), 3);
        assert_eq!(out, b"~~~");
        out.clear();
        flush_run(&mut out, Some(b'~'), 4);
        assert_eq!(out, b"!4~");
    }

    fn placement(id: u64, x: u16, y: u16, signature: u64) -> crate::kitty_graphics::SixelPlacement {
        let data: std::sync::Arc<[u8]> = std::sync::Arc::from(solid(1, 1, [255, 0, 0, 255]));
        crate::kitty_graphics::SixelPlacement {
            id,
            rect: Rect::new(x, y, 2, 1),
            z: 0,
            image_width: 1,
            image_height: 1,
            format: SurfaceGraphicsFormat::Rgba,
            source_x: 0,
            source_y: 0,
            source_width: 1,
            source_height: 1,
            x_offset: 0,
            y_offset: 0,
            target_width: 2,
            target_height: 6,
            data_fingerprint: signature,
            data,
        }
    }

    #[test]
    fn render_cache_emits_once_then_only_for_repainted_rows() {
        let mut cache = RenderCache::default();
        let image = placement(1, 4, 2, 7);
        let first = String::from_utf8(cache.render(std::slice::from_ref(&image), true, None))
            .expect("ascii sixel");
        assert!(first.starts_with("\x1b[3;5H"));
        assert!(first.contains("#0~~"));
        assert!(cache
            .render(std::slice::from_ref(&image), false, Some(&[]))
            .is_empty());

        let repainted =
            String::from_utf8(cache.render(std::slice::from_ref(&image), false, Some(&[(2, 2)])))
                .expect("ascii sixel");
        assert!(repainted.starts_with("\x1b[3;5H"));
        let elsewhere = cache.render(std::slice::from_ref(&image), false, Some(&[(1, 1)]));
        assert!(elsewhere.is_empty());
    }

    #[test]
    fn render_cache_requires_a_clear_for_removed_moved_or_changed_images() {
        let mut cache = RenderCache::default();
        assert!(!cache.needs_clear(&[]));
        let image = placement(1, 0, 0, 1);
        assert!(!cache.needs_clear(std::slice::from_ref(&image)));
        let _ = cache.render(std::slice::from_ref(&image), true, None);

        assert!(cache.needs_clear(&[]));
        assert!(cache.needs_clear(&[placement(1, 1, 0, 1)]));
        assert!(cache.needs_clear(&[placement(1, 0, 0, 2)]));
        assert!(cache.needs_clear(&[placement(2, 0, 0, 1)]));
        assert!(!cache.needs_clear(&[placement(1, 0, 0, 1)]));
    }

    #[test]
    fn render_cache_repaints_when_only_stacking_or_scale_changes() {
        let mut cache = RenderCache::default();
        let image = placement(1, 0, 0, 1);
        let _ = cache.render(std::slice::from_ref(&image), true, None);

        let mut restacked = image.clone();
        restacked.z = 4;
        assert!(cache.needs_clear(std::slice::from_ref(&restacked)));
        let _ = cache.render(std::slice::from_ref(&restacked), true, None);

        let mut rescaled = restacked;
        rescaled.target_width = 20;
        rescaled.target_height = 60;
        assert!(cache.needs_clear(std::slice::from_ref(&rescaled)));
        let output = cache.render(std::slice::from_ref(&rescaled), false, Some(&[]));
        assert!(
            String::from_utf8_lossy(&output).contains("\"1;1;20;60"),
            "a rescaled image is re-emitted: {output:?}"
        );
    }

    #[test]
    fn render_cache_tracks_rows_for_patch_fallback() {
        let mut cache = RenderCache::default();
        let _ = cache.render(&[placement(1, 4, 7, 1)], true, None);
        assert!(cache.intersects_rows(&[7, 8]));
        assert!(!cache.intersects_rows(&[6, 9]));
        cache.reset();
        assert!(!cache.intersects_rows(&[7]));
    }

    #[test]
    fn render_cache_orders_overlapping_images_by_z() {
        let mut cache = RenderCache::default();
        let mut low = placement(2, 0, 0, 1);
        low.z = -1;
        low.target_width = 2;
        let mut high = placement(1, 0, 0, 2);
        high.z = 5;
        high.target_width = 4;
        let output = cache.render(&[high, low], true, None);
        let text = String::from_utf8(output).expect("ascii sixel");
        let low_at = text.find("\"1;1;2;6").expect("low image");
        let high_at = text.find("\"1;1;4;6").expect("high image");
        assert!(low_at < high_at, "lower z is painted first: {text:?}");
    }
}
