// SPDX-License-Identifier: MIT
//! Hybrid state geometry over the one Memory KV Object and Request Version.
//! No allocation, row-slot assignment, transfer, publication or runtime loop.
use modelos_core::gpu::program::{zero_copies, CopyOperands};
use crate::qwen::binding::Model;
use super::image::{Layer, Schema};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::Result;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    kv_tokens: u32,
    state_slots: u32,
    primary_slots: u32,
    requests: u32,
    columns: u32,
    recurrent_slots: u32,
    gdn_layers: u32,
    attention_layers: u32,
    conv_cell: u64,
    recurrent_cell: u64,
    conv_layer: u64,
    recurrent_layer: u64,
    recurrent_offset: u64,
    history_offset: u64,
    history_layer: u64,
    hidden_offset: u64,
    hidden_row: u64,
    pub(crate) kv_offset: u64,
    mtp_kv_offset: u64,
    kv_row: u64,
    kv_plane: u64,
    bytes: u64,
}
impl Layout {
    /// Initialize fresh recurrence rows before their first reader. Prompt
    /// convolution supplies zero history itself and writes its complete state;
    /// decode convolution still needs its explicit zero initialization.
    /// All copies precede the reader in the same Program and publish no Version.
    pub fn initialize_rows(
        &self,
        rows: &[u32],
        prefill: bool,
        state: MappedRange<'_>,
        zeros: MappedRange<'_>,
        mut emit: impl FnMut(CopyOperands) -> Result<()>,
    ) -> Result<()> {
        if rows.is_empty() { return Ok(()); }
        let mut source = zeros;
        for rank in 0..self.gdn_layers {
            let (conv, recurrent) = self.gdn(rank, state);
            for (bank, cell) in [(conv, self.conv_cell), (recurrent, self.recurrent_cell)]
                .into_iter().skip(usize::from(prefill)) {
                for run in rows.chunk_by(|a, b| *b == *a + 1) {
                    let destination = bank.sub(u64::from(self.canonical_slot(run[0])) * cell, cell * run.len() as u64);
                    for copy in zero_copies(source.address(), destination.address(), destination.bytes(), source.bytes()) {
                        emit(copy)?;
                    }
                    if destination.bytes() > source.bytes() { source = destination; }
                }
            }
        }
        Ok(())
    }
    /// GDN state is a fixed prefix. Changing KV capacity never changes its
    /// relative addresses; the owner still fences any physical relocation.
    pub fn for_tokens(schema: &Schema<'_>, tokens: u32) -> Self {
        let f = schema.facts();
        let [heads, values, key_dim, value_dim, conv_width] = schema.linear_geometry();
        let slots = schema.state_slots();
        let attention = (0..f.layers).filter(|&i| schema.layer(i) == Layer::Attention).count() as u32;
        let gdn = f.layers - attention;
        let channels = (2 * (heads as u64 * key_dim as u64)) + (values as u64 * value_dim as u64);
        let conv_cell = (channels * (conv_width as u64 - 1)) * 2;
        let recurrent_cell = ((values as u64 * key_dim as u64) * value_dim as u64) * 4;
        let columns = schema.mtp().columns();
        // Only Request leases (and the reserved MTP slot0) address canonical
        // recurrent rows. The compiled slots still size the convolution,
        // history and hidden banks the convolution kernel indexes.
        let primary = (f.batch + u32::from(columns != 0)).min(slots);
        let recurrent_slots = if columns == 0 {
            primary
        } else {
            primary + ((columns - 1) * f.batch)
        };
        let conv_layer = conv_cell * slots as u64;
        let recurrent_layer = recurrent_cell * recurrent_slots as u64;
        let recurrent_offset = ((conv_layer * gdn as u64) + 255) & !255;
        let history_offset = ((recurrent_offset + (recurrent_layer * gdn as u64)) + 255) & !255;
        let history_layer = (conv_cell * slots as u64) * columns as u64;
        let hidden_offset = ((history_offset + (history_layer * gdn as u64)) + 255) & !255;
        let hidden_row = f.hidden as u64 * 2;
        let hidden_plane = (slots as u64 * columns as u64) * hidden_row;
        let kv_offset = ((hidden_offset + hidden_plane) + 255) & !255;
        let kv_row = f.kv_heads as u64 * f.head_dim as u64; // original FP8 K/V
        let kv_plane = (((tokens as u64 + 1) * kv_row) + 255) & !255; // reserved sink0
        let mtp_kv_offset = kv_offset + ((kv_plane * 2) * attention as u64);
        let bytes = if columns == 0 {
            mtp_kv_offset
        } else {
            mtp_kv_offset + (kv_plane * 2)
        };
        // The one State Object is mapped as complete MMU pages. An extra
        // pair of FP8 planes no longer inherits the old32-plane alignment.
        let bytes = (bytes + 4095) & !4095;
        Self {
            kv_tokens: tokens,
            state_slots: slots,
            primary_slots: primary,
            requests: f.batch,
            columns,
            recurrent_slots,
            gdn_layers: gdn,
            attention_layers: attention,
            conv_cell,
            recurrent_cell,
            conv_layer,
            recurrent_layer,
            recurrent_offset,
            history_offset,
            history_layer,
            hidden_offset,
            hidden_row,
            kv_offset,
            mtp_kv_offset,
            kv_row,
            kv_plane,
            bytes,
        }
    }
    pub fn has_mtp(&self) -> bool {
        self.columns != 0
    }
    pub fn mtp_columns(&self) -> u32 {
        self.columns
    }
    pub fn hidden_row_bytes(&self) -> u64 {
        self.hidden_row
    }
    /// Source SG slot0 is legal; original CUDA MTP slot0 is reserved. The
    /// source's convolution capacity and row strides stay intact with a
    /// one-slot bias.
    pub fn canonical_slot(&self, lease: u32) -> u32 {
        lease + u32::from(self.has_mtp())
    }
    pub fn recurrent_slot(&self, lease: u32, column: u32) -> u32 {
        if column == 0 {
            self.canonical_slot(lease)
        } else {
            (self.primary_slots + ((column - 1) * self.requests)) + lease
        }
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn kv_tokens(&self) -> u32 {
        self.kv_tokens
    }
    pub fn state_slots(&self) -> u32 {
        self.state_slots
    }
    pub fn layer_counts(&self) -> [u32; 2] {
        [self.gdn_layers, self.attention_layers]
    }
    pub fn cell_bytes(&self) -> [u64; 2] {
        [self.conv_cell, self.recurrent_cell]
    }
    pub fn kv_row_bytes(&self) -> u64 {
        self.kv_row
    }
    pub fn kv_plane_bytes(&self) -> u64 {
        self.kv_plane
    }
    pub fn gdn<'a>(
        &self,
        rank: u32,
        state: MappedRange<'a>,
    ) -> (MappedRange<'a>, MappedRange<'a>) {
        let rank = u64::from(rank);
        (
            state.sub(rank * self.conv_layer, self.conv_layer),
            state.sub(
                self.recurrent_offset + (rank * self.recurrent_layer),
                self.recurrent_layer,
            ),
        )
    }
    pub fn kv<'a>(
        &self,
        rank: u32,
        state: MappedRange<'a>,
    ) -> (MappedRange<'a>, MappedRange<'a>) {
        let rank = u64::from(rank);
        let at = self.kv_offset + ((rank * 2) * self.kv_plane);
        (
            state.sub(at, self.kv_plane),
            state.sub(at + self.kv_plane, self.kv_plane),
        )
    }
    pub fn convolution_histories<'a>(
        &self,
        rank: u32,
        state: MappedRange<'a>,
    ) -> MappedRange<'a> {
        let rank = u64::from(rank);
        state.sub(
            self.history_offset + (rank * self.history_layer),
            self.history_layer,
        )
    }
    pub fn mtp_kv<'a>(
        &self,
        state: MappedRange<'a>,
    ) -> (MappedRange<'a>, MappedRange<'a>) {
        (
            state.sub(self.mtp_kv_offset, self.kv_plane),
            state.sub(self.mtp_kv_offset + self.kv_plane, self.kv_plane),
        )
    }
    /// True-target rows survive Step retirement for accepted-prefix promotion
    /// and checkpoints. Draft intermediates belong to the Step workspace.
    pub fn mtp_hidden<'a>(
        &self,
        state: MappedRange<'a>,
        lease: u32,
        column: u32,
    ) -> MappedRange<'a> {
        let slot = self.canonical_slot(lease);
        let index = (slot as u64 * self.columns as u64) + column as u64;
        state.sub(self.hidden_offset + index * self.hidden_row, self.hidden_row)
    }
}
impl Model<'_, Schema<'_>> {
    /// The Program selects the accepted convolution, recurrent and true-hidden
    /// columns across all layers with the original PyTorch rank-three BF16
    /// index-select. Recurrent state
    /// is copied as raw pairs of 16-bit storage words, preserving its FP32 bits.
    /// `indices` contains the zero-based column and the physical recurrent slot;
    /// the declared peer publishes both before the GPU acquires its release.
    pub fn promote_mtp(
        &self,
        layout: Layout,
        state: MappedRange<'_>,
        lease: u32,
        indices: [MappedRange<'_>; 2], cores: u32, ports: [(u16, u64); 2],
        mut sink: impl FnMut(modelos_core::gpu::program::Step<'_>, &mut dyn Iterator<Item = (usize, u16, u64, u64)>) -> Result<()>,
    ) -> Result<()> {
        let slot = u64::from(layout.canonical_slot(lease));
        let hidden = layout.mtp_hidden(state, lease, 0);
        for (source, destination, cell, rows, index, layers, source_stride, destination_stride) in [
            (state.address() + layout.history_offset + slot * u64::from(layout.columns) * layout.conv_cell,
                state.address() + slot * layout.conv_cell, layout.conv_cell, layout.columns, 0, layout.gdn_layers, layout.history_layer, layout.conv_layer),
            (state.address() + layout.recurrent_offset,
                state.address() + layout.recurrent_offset + slot * layout.recurrent_cell, layout.recurrent_cell,
                layout.recurrent_slots, 1, layout.gdn_layers, layout.recurrent_layer, layout.recurrent_layer),
            (hidden.address(), hidden.address(), layout.hidden_row, layout.columns, 0, 1, 0, 0),
        ] {
            self.schema().recipe.stage(b"promote", 0, |name| Ok(match name {
                b"columns" => (cell / 2) as i64, b"vocab" => rows.into(), b"layers" => layers.into(), b"cores" => cores.into(),
                b"source_layer_stride" => (source_stride / 2) as i64,
                b"destination_layer_stride" => (destination_stride / 2) as i64,
                _ => return Err(modelos_core::gpu::Error::Unsupported),
            }), &[destination, source, indices[index].address()], (&|_| (0, 0), &[ports[0], ports[0], ports[1]]), &mut sink)?;
        }
        Ok(())
    }
}
