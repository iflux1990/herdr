//! Ordered, local-only graphics output. Upload pixels stay raw until output I/O.
#[cfg(test)]
use std::io::{self, Write};
use std::sync::Arc;

use crate::protocol::SurfaceGraphicsFormat;
use ratatui::layout::Rect;

#[derive(Clone, Debug)]
pub(crate) enum GraphicsOperation {
    Bytes(Vec<u8>),
    Upload { control: String, data: Arc<[u8]> },
}

/// One visible image piece that the host terminal must receive as Sixel
/// instead of Kitty graphics. The client encodes this lazily so unchanged
/// images keep their cached Sixel bytes across frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SixelPlacement {
    /// Stable across frames for the same source image piece and position.
    pub(crate) id: u64,
    pub(crate) rect: Rect,
    pub(crate) z: i32,
    pub(crate) image_width: u32,
    pub(crate) image_height: u32,
    pub(crate) format: SurfaceGraphicsFormat,
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) source_width: u32,
    pub(crate) source_height: u32,
    pub(crate) x_offset: u32,
    pub(crate) y_offset: u32,
    pub(crate) target_width: u32,
    pub(crate) target_height: u32,
    pub(crate) data_fingerprint: u64,
    pub(crate) data: Arc<[u8]>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct GraphicsOutput {
    pub(crate) operations: Vec<GraphicsOperation>,
    /// Placements to encode as Sixel once the client knows which host rows
    /// this frame repainted. Always empty for Kitty hosts and headless output.
    pub(crate) sixel: Vec<SixelPlacement>,
}

impl GraphicsOutput {
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Self {
        let mut output = Self::default();
        output.push_bytes(bytes);
        output
    }

    pub(crate) fn push_bytes(&mut self, bytes: Vec<u8>) {
        if !bytes.is_empty() {
            self.operations.push(GraphicsOperation::Bytes(bytes));
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.operations.is_empty() && self.sixel.is_empty()
    }

    pub(crate) fn extend(&mut self, other: Self) {
        self.operations.extend(other.operations);
        self.sixel.extend(other.sixel);
    }

    #[cfg(test)]
    pub(crate) fn into_inline_bytes(self) -> Vec<u8> {
        debug_assert!(
            self.sixel.is_empty(),
            "sixel output is encoded by the client"
        );
        let mut bytes = Vec::new();
        for operation in self.operations {
            match operation {
                GraphicsOperation::Bytes(next) if bytes.is_empty() => bytes = next,
                GraphicsOperation::Bytes(next) => bytes.extend(next),
                GraphicsOperation::Upload { control, data } => {
                    super::encode_kitty_data(&mut bytes, &control, &data);
                }
            }
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_fallback_preserves_order_and_chunk_encoding() {
        let data: Arc<[u8]> = Arc::from(vec![42; super::super::KITTY_CHUNK_BYTES + 1]);
        let control = "a=t,t=d,f=24,s=1,v=1,i=7,q=2";
        let mut output = GraphicsOutput::default();
        assert!(output.is_empty());
        output.extend(GraphicsOutput::from_bytes(b"before".to_vec()));
        output.operations.push(GraphicsOperation::Upload {
            control: control.into(),
            data: Arc::clone(&data),
        });
        output.extend(GraphicsOutput::from_bytes(b"after".to_vec()));
        let mut expected = b"before".to_vec();
        super::super::encode_kitty_data(&mut expected, control, &data);
        expected.extend_from_slice(b"after");
        assert_eq!(output.into_inline_bytes(), expected);
    }

    #[test]
    fn inline_write_propagates_io_errors() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::from(io::ErrorKind::BrokenPipe))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        assert_eq!(
            super::super::write_kitty_data(&mut Broken, "a=t,t=d,f=32", &[1, 2, 3, 4])
                .unwrap_err()
                .kind(),
            io::ErrorKind::BrokenPipe
        );
    }
}
