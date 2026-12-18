# Qwen3.5 native architecture

`Schema::parse` retains the borrowed `Recipe` for lowering and workspace sizing.
It bounds and borrows view/layer tables and rejects unknown layer kinds at entry;
indexed access reads those admitted tables directly.
Context layout checks only the inline schema marker; binding parses those
bytes once, including the MTP descriptor and recipe. Original compiled records and matrix templates remain in the publisher's
`hybrid-source.bin` input; they are absent from the deployed metadata.
The Image's `modelos.recipe` carries the ordered launches and copies for
embedding, norm, mixing, feed-forward, draft, head and prompt GDN stages. `tools/arch/hybrid.rs`
lowers the specialization and exact matrix templates when the Image is
published. At runtime the OS composer walks `modelos.arch`; `Wave` supplies
graph-resolved buffer, weight and table operands to `Recipe::stage`; named
inputs carry only scalar round facts. The Image producer resolves weight names
to tensor ordinals, and `Places` binds those ordinals directly through the
retained Mapping. Variable-length GDN
verification visits fixed physical rows, with each token's state slot in the
existing GDN index table, restoring prior selections before replacing histories. Original parameter
banks are compared through the public `Recipe::launch_frame` evaluator. The GDN
fixture retains only consumed ABI values, without a production metadata type.
Verification saves each convolution column, then runs the fused recurrence;
accepted-column promotion supplies canonical state before draft priming. The
original PyTorch rank-three index-select traverses every GDN layer in one
convolution launch and one recurrent launch, followed by the hidden selection.
Its layer strides preserve the existing State layout and FP32 storage bits;
the original caller's grid uses the slice size and eight blocks per GPU core.

Each wave binds its dynamic COPY operands once: fresh state clears, convolution
history ports, saved target hidden rows and prompt head gathers. Verification
saves a Request's contiguous hidden columns in one COPY, with the same byte
extent and ordering before accepted-column promotion. Attention staging uses
page counts and preserves the original compact indptr/last-page semantics.
The retained Request arena supplies native index views; row metadata neither
packs nor uploads page prefixes. A single Request publishes its reserved view
once; subsequent prefill targets reuse that table without an index COPY.
Decode still repairs the rows overwritten by padded sink entries, while drafts
read their Request's original index view. The template key includes COPY count
so initial publication and retained-table rounds select their own recordings.
At the full row envelope, adjacent token IDs, store indices, rotary position
planes and the fixed table island share one COPY and acquire: metadata uploads
fall from four to one, with the same byte extent. Draft IDs follow the island
and remain in the retained draft snapshot. The three position axes are staged from
one CPU plane, including padded sink rows.
Multiple Requests assemble their compact CSR indices directly from the same views. Recording
consumes that table's explicit port order, including the verification recipe's
`copy.source`, `copy.destination` and `copy.bytes` inputs. Cached replay patches
the retained slots from the table without evaluating recipes or recording commands.
Recipe evaluation carries graph operand ports, bases and scales into the
existing argument relocations without reverse lookup of pointer addresses.
Each binding supplies its current readback, workspace, state, metadata, zero
source and tensor-bank bases. Parking ends the model's views and drains its
slots; C7 retains the immutable template until its actual backing retires.
Wake binds the retained template to new mappings without recording it again.

The Image's records (`Schema`,
`mtp::Descriptor`, the shape templates) are checked only for their own header
and record bounds; their fields are not cross-checked against each other or
against the model facts, and operand sizes are not re-checked at build time.

The Image's `gated_delta` stage emits convolution/unpack, recurrence and
gated RMSNorm using owner-retained projections, state, slot indices, weights
and scratch. The `draft` stage also supplies every MTP projection, including
its split-K reduction and semaphore clear. Triton's specialization and the
checkpoint supply all dimensions; no allocation, scheduling, state commit or
device arithmetic lives here. Fresh prompt convolution uses its existing `has_initial=false` table entry:
it supplies zero history and writes the complete convolution state, including
short prompts. Only recurrence is cleared before that parallel prompt kernel;
decode retains both convolution and recurrence initialization. These copies
use the common zero-prefix encoder on the same Program and completion fence.
Adjacent fresh leases share a contiguous clear in each state bank, allowing
that encoder to double the initialized prefix across row boundaries. Later
banks and layers reuse the largest already cleared run in the same Program,
so they do not rebuild a zero prefix from the small immutable zero page. Gaps
and previously live rows stay outside each clear.

Decode recurrence updates its bound state in place. The final norm may reuse
dead projection scratch, as the original worker does.

The full tensor binding, attention, NVFP4 MLP/head and Runtime integration are
still being implemented. This module alone is not a servable model.
Flash's Strata-specific GDN ABI remains separate; both use the common cubin
loader, `image::modules::Entry`, Mapping and Program recorder.

`python3 -m models.qwen3_5.capture INVENTORY --output OUTPUT` reconstructs the
source specialization and operand fixture from a retained inventory. It joins
Triton tensor metadata to the witnessed function and checks the entry's actual
ELF parameter layout. It neither initializes CUDA nor changes kernel bytes.
The small fixture records original B3 operands and three complete parameter
banks; their source provenance is in `tests/fixtures/qwen35-gdn.json`.

Run `qwen35_gdn` through `models/Cargo.toml` with the canonical Cargo target.
Set `MODELOS_GDN_CAPTURE` to the original kernel-capture directory and include
the ignored original-ELF case to inspect the retained binaries. All cases are
CPU checks of parameter construction and actual Mapping bounds. They do not
establish GPU execution, state initialization, numeric agreement or B16 serving.

The FP8 quantizer and GEMV launch frames live in the common Recipe. The
publisher selects their original static scale, row stride and tile constants;
runtime stages supply the retained tensors. `qwen35_linear` compares original
B1 parameter bytes and geometry, strided B16 quantization and captured CUBIN
layouts through the same Recipe evaluator. These are CPU argument checks.

`--kind fp8-bank` on the source decoder emits every FP8 projection in the
production-replayed B1 template, with named source weight/input-scale/alpha
bindings. GEMV dimensions and tile sizes come from the original demangled
template specialization. Set `MODELOS_FP8_BINDINGS` to this binary when
including the complete-bank case in `qwen35_linear`; set `MODELOS_FP8_CAPTURE`
to its raw module directory for the original-CUBIN case.

`tools/arch/hybrid.rs` converts original CUTLASS, FP8 XMMA and nvjet source
records into common Recipe frames and stage address expressions at publication.
The runtime has no separate template parsers or Mapping binders for these
formats. Parameter seeds, operand offsets, launch geometry and required XMMA
workspace resets are carried by the Recipe. The retained source banks and
fixtures are unchanged; their byte comparisons use this same publisher and
production evaluator.

`python3 -m models.qwen3_5.blockscaled INVENTORY --layouts LAYOUTS --output BANK`
reads metadata from the host-only original SDK layout observer. Set
`MODELOS_FP4_BINDINGS` to this retained bank when including the three scoped
`qwen35_blockscaled` CPU cases. They cover every captured B1 MLP/head call,
all three tile/stride variants, owned-view relocation and metadata bounds;
they establish no GPU inference or B16 serving result.
`--linear-variants` on both FP4 source decoders selects the post-load
representative graphs and their current tensor identities. The publisher selects those row geometries into the same Recipe; no serving
process is added.

The Image recipe emits the original BF16/E4M3 plain and fused SiLU/mul NVFP4
ABIs. Quantized bytes cover actual rows, scale bytes include the source's
128x4/8x4 padding, and the fused input retains both activation halves. Its
per-expert mask and scale are named owner-retained data. A dense mask stores
the physical row count; the kernel, rather than the recipe, performs gating
and quantization. Launch geometry comes from source shape/device selection.

`python3 -m models.qwen3_5.quantization INVENTORY --fp4-bindings FP4_JSON
--output BANK` joins every quantized output to the following FP4 GEMM in the
actual graph order and resolves the original global scale tensor. It checks
the actual ELF parameter layout. The `qwen35_quantization` CPU cases consume
this bank with `MODELOS_FP4_QUANTIZATION`; they compare original calls and
check real Mapping extents for sixteen rows and multiple expert masks/scales.

The Image recipe stages serialize the original FlashInfer BF16-query/FP8-KV
attention, its base-two LSE merge, Q/K RoPE, sigmoid gate and MTP input.
`tools/arch/hybrid.rs` consumes the original specialization geometry and
records these parameter layouts; runtime supplies the retained addresses and
round facts. There is no separate leaf builder for these stages.

`python3 -m models.qwen3_5.attention INVENTORY --layouts LAYOUTS --output BANK`
reads the actual generated SDK layout and both entries' original ELF tables.
It pairs attention and merge operands in graph order. Source KV/context
capacities come from the retained stock-engine log and original pool shape;
the conservative fixture spans do not inspect GPU plan contents. Whole-wave
forward and prompt tests exercise attention through the Image recipe stages;
these CPU checks do not establish GPU inference.

`plan::Configuration::stage` fills the attention tables from sequences whose
pages are held by the model's Memory reservations. The caller supplies CPU
aliases of its mapped table buffers. The returned row/index/block/partial
counts feed the Image's attention and merge stages. Direct attention
uses one KV tile; split attention uses the selected chunk size and a merge
indptr for each real query row. Staging directly returns the summary from
the retained sequences and charged tables. No allocation, admission or queue is added.
Target verification keeps the original causal entry while using decode's
chunk planner and split merge. Its query tables hold every candidate query;
padded matrix rows add no Request or KV sink to that plan. Target decode/verify
launches use a retained power-of-two capacity of the staged CTA count, capped
at the charged extent. Short draft windows use the same split-KV planner and
merge, with a fixed grid over their charged split capacity while device
acceptance selects live query tables and validity. Their partial/LSE buffers
retain that capacity even when the sampler gathers one row. Large prompt
primes retain direct EXTEND. Target capacity selects the cached Program.

## Model Image inputs

The module composes original SGLang, PyTorch, FlashInfer and cuBLAS entries
through the common `image::modules::Entry`/`Sequence`. Leaf builders borrow actual
`MappedRange`s; callers retain their owners, exclude conflicting aliases and
publish state at the common completion fence. GPU arithmetic stays in the
original binaries.

`image::Schema` interprets the model's opaque `modelos.qwen3_5` Image input:
scalar/strided tensor views, shared physical extents, hybrid layer kinds,
Gated DeltaNet dimensions and original FP4/FP8 shape templates. The common
native directory carries byte extents and original modules. The model owns
all arithmetic dtype, packing and specialization facts. Its source producer
is `models/qwen3_5/image.py`, using the same native v3 header, descriptor,
binding and module loader as the existing Qwen path.

The current constructors and Image metadata have CPU source comparisons.
Complete architecture composition, activation and native inference remain
under implementation; Image publication alone establishes none of those.


`state::Layout` derives the FP8 K/V planes and fixed convolution/recurrent
prefix from the same Image schema. All layers, the compiled convolution state
slots and the recurrent rows that Request leases address are charged through
the existing Memory pool. KV growth preserves GDN relative
addresses. With MTP, activation charges the fixed candidate state for all
Request leases and starts positional KV at one prompt Step. The common owner
grows that pool from pending demand up to the 262,144-token Image ceiling,
using the same GPU-mapped pool in RAM when a larger VRAM extent does not fit.
Its checkpoint projector borrows the original KV reservation and shared Mapping, reads
only the committed Version prefix and emits the shared opaque `Region` ABI.
The caller retains the existing row lease and excludes writers until the
common copy completion. The projector allocates nothing and grants no read
lease, snapshot publication or GPU readiness.

`qwen::binding::Model<Schema>` owns architecture semantics over the existing NativeBinding.
It selects Gemma weights
according to the original norm entry's convention, and returns borrowed
MappedRanges and exact original B1/B16 matrix templates. It does not allocate,
upload, pad requests, own state or publish readiness. Non-template kernel
specializations and Step/activation composition still need implementation.

The publisher's `specialization::Table` reads the original private metadata tail. Each
original kernel has an explicit operation, common program ordinal, launch
witness and nine scalar/constexpr words. Source addresses and raw argument
blocks stay outside the bank. `python3 -m models.qwen3_5.specializations`
decodes retained captures; `python3 -m models.qwen3_5.extend --help` plans or
publishes the metadata extension inside the sole existing Image's padding.
Its dry run writes small header/directory/schema receipts. Publication holds
both canonical writer leases, changes no model weight/program bank, and
publishes the valid common header last. The cache-tracking identity describes
SGLang's reference cache policy; native state publication still belongs to
the one Memory owner and needs Step composition. The published `modelos.program`
facts declare the GDN chunk, convolution tile and decode/prompt attention tiles.
Indexed gathers and accepted-column promotion consume `modelos.recipe` stages;
their program, grid limit and source stride are declared with the launch frame.

The original CuTe norm entries are Gemma variants with internal weight bias
+1, as confirmed by their captured operands and installed source. All native
norm bindings therefore select raw `.weight`; `.gemma_weight` remains an
exported alternative for other original entry conventions. The source fixture
`tests/fixtures/qwen35-norm-weights.txt` records all 129 norm operands.

`workspace::Layout` describes one owner's scratch for the original 1/16-row
matrix shapes. `forward::Wave` binds the composed stages for all 64 layers, head, FP32 casting and
the original Torch ArgMax. It borrows caller-retained ids/positions, exclusive
GDN row indices and attention tables staged from the same KV reservations.
The owner initializes immutable zeros and fresh state cells through actual
data fences. Every build refusal discards the complete staged DAG.
The retained MTP recorder reads the program ordinal directly from each borrowed Recipe
Step and uses the uploaded Image registry by its published dispatchable ordinal; callable-only
program records take no registry slot. This is a recipe, without a queue or runtime loop.
Full-attention MLPs retain the source's BF16 activation materialization; GDN
MLPs use the original fused SiLU quantizer. Native snapshots use the existing
Memory projector; the recipe has no separate SGLang prefix-cache destination.
Parallel prefill and 2..15-row padding remain work.

The wave borrows the owner's `binding::Layer` frame of layer kinds and state
ordinals. Tensor operands resolve directly from graph weight ports; verification
selects its four GDN weights from those same declared tensor identities. Schema retains
the MTP descriptor, Recipe and Program graph parsed once
at Image admission; each Wave only computes its row/chunk-dependent layout.
The frame and all mapped tensor owners remain
retained through Step drainage. The common-recording host case additionally
accepts `MODELOS_QWEN35_IMAGE` for the actual sole model disk; its original
module relocation is real CPU work, with upload/data/tails emulated.

`metadata::Round` writes frozen Work tokens and retained KV assignments directly
into hybrid operands and the existing FlashInfer tables. `metadata::Port`
retains coherent source/destination aliases and emits publication in the same
Program. Its unsafe prepare contract retains all actual reservations/row
leases and excludes writers through Step drainage. `state::Layout::initialize_rows`
clears only newly admitted GDN rows, doubling the first fresh row's zero prefix
and copying it to the other fresh rows with the common CE recorder. COPY ports
bind these addresses, so adjacent and separated leases reuse one shape. The wave
stages this before its first state reader; it does not publish a Version.
`Scratch::bind` borrows the activation owner's immutable zero source and
coherent sampled-output range; neither has a second workspace allocation.
Target publication patches five COPY ports: padded input IDs, store positions,
MRope planes, one fixed table island and the used KV list. The table island
includes GDN chunk/verification tables and ends at the padded attention grid's
validity mask; unused mask capacity is neither cleared nor uploaded. One CE
release/acquire covers the island instead of one per field. Draft
variants share each Request's published KV list. Constructors establish no device readiness. The shared activation/runtime binding is described below.

`Model::bind_inline` reads the explicit CPU-readable RAW view inside the
retained native directory. It never derives a CPU pointer from a GPU tensor
address. Fresh Image plans include that view; for the existing sole disk,
`python3 -m models.qwen3_5.inline DIRECTORY --receipt RECEIPT --dry-run` writes
small preview receipts, and omitting `--dry-run` publishes the same-Image tail
under both canonical writer leases. The original model banks stay fixed and
the valid common header is written last. Later `extend` updates the private
bank schema and its inline view together. No architecture content is parsed
by the common OS directory. The shared binding below still requires actual
GPU initialization before it can execute requests.

`activation::FACTORY` supplies the existing OS model ports over one charged
context and parameter frame. It borrows directory metadata, keeps the owner's
actual state stride, and retains layer kinds and state ordinals beside the common native
`Binding`. Binding carries GDN and attention ranks through the layer traversal;
state addresses use those ordinals without scanning Schema prefixes. The
executable factory can delegate this checked schema to it;
the OS selects no architecture by model name. Metadata alias initialization
precedes parameter initialization in the actual Resources/Acceptance path,
so the context constructs its serializer once the actual token count is known.

`rounds::Rounds` holds architecture operands only. The existing native compiler
selects that recipe and uses the same Inputs, Readback, Memory assignments,
Compiled, Submission, Step and Commit. Initial prompt continuation consumes
one known token per live row and omits head/sampling. Direct attention uses
the original paged entry without split merging. The currently available
physical matrix shapes remain one and sixteen rows. Partial live batches use
the padding contract below; parallel prefill still needs original-entry support.

GDN state mutates in place. A cancelled/failed accepted Step retains its
current Program, writer and pins for recovery, and blocks old-Version exposure;
an append-only KV abort is insufficient. Runtime checkpoint requests use
the current-state hybrid codec described below. CPU
owner tests exercise prompt/decode Commit and warm cancellation with real
Memory/MMU metadata and emulated aliases, activation, math and final releases.
No CPU check grants actual GPU initialization, numerical or timing evidence.

For two through fifteen live rows, metadata stages sixteen physical rows.
Padded rows use token/position/store index0, GDN index-1 and an attention
sequence reading immutable KV page0. They own no reservation, Version or GDN
row lease. Only live Work reaches the common Step and batch Commit; only its
output cells are read back. Extra index capacity includes repeated sink-page
entries even when every real KV token is reserved. All physical quantizer
rows are initialized through the dense-expert mask, preserving independent
matrix/norm/gate/scale rows without stale scratch.

This follows the installed original convolution's `valid_slot` masks in
`sglang/kernels/ops/attention/triton_gdn_fused_proj.py`, the packed GDN
recurrence's negative-index zero/return in `attention/fla/fused_recurrent.py`,
and StoreKV's `reserved_skip_index` in `kernels/jit/csrc/elementwise/kvcache.cuh`.
The actual captured recurrence PTX branches before state loads, and captured
convolution arguments select PAD_SLOT_ID=-1/NUM_STATE_SLOTS=19. Original
FlashInfer `quantize_with_block_size` and `cvt_fp16_to_fp4_expert` index scales
within each row in `nv_internal/tensorrt_llm/kernels/quantization.cuh`.
The default activation requests all KV tokens declared by the Image for B16;
it uses the same one Memory owner and fixed GDN prefix.

`qwen::checkpoint::Checkpoint::hybrid` binds the exact current GDN row and contiguous
Memory-reserved FP8 KV prefix to the common Snapshot/COPY interface. It reuses
the runtime's retained state mapping, rebound at activation and growth. Its
opaque schema contains model geometry and layer kinds, without physical
addresses, GDN row numbers or pool capacity. A fresh target can use its own
row, KV indices and a grown backing.
Layout selection computes the Version and workspace once; encoding consumes that
selected layout in one pass with the reservation's physical row bases computed
once. Serialization does not copy data, publish
a Version or provide a data lease; the existing owner retains all allocations
and freezes producers through the actual copy Step and restore fence.

The recurrent state supports only its current consumed position. An earlier
SavePrefix has no corresponding old GDN row and returns no runtime projection;
the generic prefix service skips it. Current-position SAVE/SAVE_PREFIX and
fresh-target RESTORE include all convolution, recurrence and full-attention
KV regions. The owner supplies the saved Version and excludes writers through
completion; short encodings leave the caller's output untouched. Current
single-token prefill waves can expose interior prompt checkpoints before the
next wave mutates the state. Parallel prefill must preserve that boundary or
supply original captured state-tracking support.

The Image recipe carries nine original parallel GDN entry ABIs,
including variable token/sequence/chunk grids and the original in-place state
stride. `models.qwen3_5.prefill` decodes witnessed production tensor views,
ELF parameter layouts and explicit constexpr/scalar facts on the host.
The Image publisher consumes the specialization records directly when
lowering those entries to Recipe stages; existing decode operation IDs stay unchanged. The
prefill norm is a separate original variant with three-dimensional Z and four
rows per block. Dense Q/K/V inputs and live variable-length tables must come
from the same model owner. The same `gdn_prompt` stage lowers these entries for parallel prompt waves;
`prompt_tables::Shape` carries the live dimensions shared with table staging. The Image extension producer packages their original entries
and address-free templates through the existing common directory.

The recipe's `prefill_qkv` frame binds the installed original strided BF16 Q/K/V
helper with fresh Mapping views and runtime token/head strides. Its three
dense outputs feed the original Q/K L2 entries and dense V input of the chunk
recipe. The source observer follows both actual L2 pointer flows and exact
module-loaded identities at 128/2,048 rows. Original-library sample comparisons
and native host ABI comparisons remain distinct from native GPU validation.

The publisher lowers the exact original large-row nvjet FP8 TMA shapes. The source
observer decodes explicit quantizer/model/output roles and original SASS, then
removes captured addresses, unused workspace and suffix padding. Each template
retains the original two hardware descriptors and lane layout tables. The
common entry binder publishes each invocation's CB0 base at 0x110 for original
grid-constant TMA readers. Image template kind 3 selects this exact shape through
the same projection recipe. Complete parallel prompt integration and native
GPU qualification remain separate work.

`models.qwen3_5.upgrade` extends the sole existing Image under both canonical
writer leases. A bounded reverse move opens private-metadata space before the
rotary/code tail, preserving all coalesced tensor aliases and Program IDs.
Small metadata/source-path receipts and the preview reader permit full original
CUBIN relocation before publication. The valid header is written last, with
read-after-write byte differences recorded as numbers. No second Image or
program-bank output is created.

Prompt and verification GDN operands share attention's `QueryIndptr` token
prefix sums. `prompt_tables::Plan` stages exclusive state-row indices,
initial-state flags, per-sequence chunk pairs and 64-bit chunk offsets from
retained Requests.
These bytes grant no row lease, state visibility or Version publication.

`modelos.arch` declares buffer shapes, sizes and order; `Graph::layout` places
them at the kernels’ original 256-byte alignment. The workspace supplies only
dynamic row/chunk counts and recipe-selected workspaces. Physical matrix and
sample rows come from the Image Recipe stage declarations; padded rows own
no Request/state slot. FP32 gating/cumulative values, dense
Q/K/V, chunk intermediates and BF16 history blocks share the owner's one
scratch Mapping. Logits and sampler storage scale with head rows. The current
prompt layout reserves direct-attention intermediates only; a partitioned
attention plan must obtain its actual larger layout before use. A maximum
2,048-token/16-Request/47-chunk arena is 903,835,904 bytes. Activation requests
this maximum once through its existing workspace port; each round takes views
inside that same Mapping.

Sampling reads `sample_rows` from that same layout; it borrows the original
buffer geometry. State views and split-K workspace sizing return their
constructed ranges and sizes directly. Activation lays out its layer table
and binding slot with the same Rust allocation layouts as dense activation.

`forward::Wave` lowers the prompt GDN stage to seventeen original kernels: projection, BA multiply and
reduction, convolution, QKV materialization, two L2 calls, gating, cumulative
sum, KKT, recomputation, recurrent state, output, gated normalization and output
projection. The source BA order is `[b,a]`. The first input norm clears only
the live PromptA tensor once per round. All GDN layers use the same varlen
layout: KKT overwrites each lower tile, and the unmodified upper tiles remain
zero until the round drains. The next round initializes its own live layout
before any KKT consumer, including after scratch shape changes.
Physical matrix padding creates no
Request or state row. Static-scale FP8 quantization, projection GEMMs and the
head sampler operate independently per row, so unused normalized and head rows
need no zero-fill COPY or CE wait. GDN, KV stores and head gathering consume
only logical rows; KKT upper tiles and fresh recurrent state still require
initialization. `prompt::gather_head` copies each actual final token's normalized
hidden row into the existing head view. The caller
finds these tails in one request-order scan and puts the copies after final
normalization and before the head in the same Step. Scratch views and recipes perform no allocation, admission or
completion publication.

`prompt::Wave` now selects parallel GDN inside the same all-layer forward
recipe. Attention uses actual logical query rows and live sequence count,
while matrix/position strides retain physical rows. Only logical rows enter
KV stores and attention gating; CE clears its unused normalized tail before
the physical output matrix. Prompt MLPs use the original dense SiLU and plain
FP4 quantizer. Decode retains its original fused policy. Final normalization
precedes head gathering; a hidden continuation emits no head or sampler.
`Model::compile_prompt` lowers this recipe through the same recording builder
and `Compiled/Submission/Step` types as decode. Its plan retains at most sixteen
small CPU value records, with no allocation or state ownership; Work counts,
slots, initial-state flags and retained table mappings must agree. The staging
bound covers both recipes, cold clears and padded matrix/head rows.

The coherent metadata port writes multi-token Work, GDN chunks, initial-state
flags and varlen attention tables without an intermediate dense serialization.
Only draft preparation writes and clears its 32-bit DraftIds plane; target
rounds use the separate 64-bit IDs and leave that unused plane untouched.
It clears physical token padding and the current launch's validity range;
unused table capacity is not consumed. Logical query rows and padded physical
rows remain distinct. Chunk-offset CPU aliases require eight-byte alignment,
and the same Program publishes metadata before state initialization or compute.

The SAME Rounds/Compiler/Binding selects decode when every Work count is
one, and parallel prompt when any count exceeds one. The owner's existing
row-budget division supplies quantum; the former per-Request one-token clamp
is removed, with the total actual rows bounded by Image.rows. Sample selection
and canonical Commit continue to use the original known prompt and retained
Work, after the actual final Step fence. Full owner-lifecycle host confirmation
passes for B1 2,048-token prompt, B16 128-token prompts, hidden continuation,
tail sampling, decode and warm multi-token cancellation. Its data, activation,
math and final fences remain emulated; this does not establish native GPU
execution.

`models/qwen3_5/boot.json` attaches the sole published model disk and its own
tokenizer through the existing builder. `python3 -m tools.build --inputs
models/qwen3_5/boot.json --debug-info --dry-run` checks those inputs without
replacing the canonical boot Image. Physical boot also needs the executable
composition root to delegate the checked inline schema to this factory.

`models.qwen3_5.references` extracts original run7 floor references, preserving
shape/batch-specific outputs and expected-versus-actual self-spread records.
Its JSONL reader splits physical newlines, preserving Unicode paragraph
separators inside JSON strings. Explicit input overrides are recorded when a
transient frozen snapshot is absent. The selected short arrays remain in the
original job; the long input comes from the retained corpus by case ID. Native
request input uses `bench/corpora/qwen35-nvfp4/reference.json` with the existing
`native-request` mode. The benchmark entries use the existing three isolated
floor shapes and five repeats, without new boot/request machinery.


`python3 -m models.qwen3_5.quantization INVENTORY --fp4-bindings FP4_JSON
--tma --output OBSERVATION` records the original 2,048-row TMA quantizer.
Its CUtensorMap is at parameter offset 128: 180 semantic bytes occupy a
256-byte bank, including a 76-byte alignment hole. The extractor checks the
original ELF ABI and joins input/scale/output tensor flow to the same graph's
following GEMM. The Image-time recipe producer normalizes five declared address
fields while retaining the exact original BF16 descriptor geometry. The
public binder already supplies the parameter-start pointer that its SASS
loads from CB0[0x348] and adds 128 to reach that descriptor.

Image template kind 4 and compiled Op `Fp4QuantTma` select the original entry
for physical 2,048-row gate/up and down projections; other row sizes retain
the existing quantizer. Both original widths (5,120 and 17,408) are exact
source witnesses. `upgrade --fp4-quant-bank OBSERVATION` adds the entry and
templates to the sole Image. Three CPU cases cover source argument equality,
fresh tensor bounds and the common Entry/Sequence encoding. Whole-prompt
CPU construction selects 128 TMA quantizers at 2,048 rows and zero at 128
rows. Actual uploads, GPU numerical execution and request timing remain
unqualified.


Current-state-only recurrence also requires a scheduling boundary before the
last prompt input when dynamic shared-prefix caching is enabled. The common
Instance passes that smaller request into its existing prefill planner,
freezes/copies the current prefix, then runs the final input and output head.
Scope-zero requests retain their full row budget. This makes the existing
current-only checkpoint codec reachable without inventing an older GDN state.


Bring-up currently enables `Sequence::trace_kernels` in `compile_mode` and
reserves one extra push word in `staging_layout`. That word is the same
owner's coherent command-arena tail, excluded from command encoding; original
QMD release1 writes kernel ordinals there. It is diagnostic metadata, never a
Step fence or a model result. The first untraced GPU run completed root 0 and
three following copies (signal 776) but not root 1 (777, kernel ordinals
18–41). Remove the explicit trace enable, tail reservation and extra staging
word before reporting serving performance. Original GPU kernel bodies and
primary completion/Version handling are unchanged.

MTP accepted-state promotion uses the Image's original BF16 index-select,
including raw 16-bit halves of FP32 recurrent state. Logical columns and
physical recurrent slots have separate Step indices because their layout
is different. The retained GPU Program also selects the preceding draft's
last hidden row. Multi-Request Steps select each mapped KV ids bank once for
both draft passes; single-Request drafts reuse the target's published table.
Readback capacity covers only the changing table
prefix and output banks; accepted-length variants retain only that prefix;
the zero source and page list stay shared through the same fence. These rows
and per-Request draft outputs live in the Step slot.
The original SGLang VerifyTreeGreedy entry publishes accepted columns on the
GPU. Original index-select then chooses physical recurrent slots, pending
inputs, metadata, tokens and hidden rows. One GPU node covers target and all
drafts; the Step retains its flight until that fence, without an AP worker or
COPY channel. Device IDs and accepted columns are admitted at retirement.

The shared `qwen` module owns binding, graph ports and checkpoint encoding
for both families. Supported target/prefill and draft passes, batch capacity
and command storage are declared in the Image's `modelos.arch` by its producer;
activation and planning borrow these records. Hybrid tensor semantics stay here.

Hybrid lowering uses the common recipe `Step` for kernels and COPYs. Its role
carries the program index and operation tag to the registry lookup; there is
no model-private command container. Public `Launch` frames own their parameter
arrays; `Step::Kernel` borrows those bytes directly.
Norm and head launches use stage frames directly, with no second runtime
geometry record or parameter-frame copy. Specialized shapes are inputs to the
same frame that emits parameters and geometry; stage evaluation never replaces
a launch's grid, block or shared size after evaluating that frame. Only the current version-four deployment
schema is accepted; source metadata is read only by the publisher.
Image-time specialization selection reads the table records directly instead
of constructing unused runtime query objects.

Metadata supplies physical rows for every target/draft scratch layout.
Hybrid preparation retains each used scratch layout beside its installed
Program. Target and draft passes reuse those layouts before binding the
current Mapping and output cells. Target hidden rows are saved directly into
their Request state; only admitted draft passes retain a full workspace snapshot
before reusing hidden scratch. Clearing the existing Program cache releases
the layouts too. Attention tiles and GDN chunk/convolution sizes are selected
once into the existing metadata layout at activation. Successfully parsed
version-four schemas expose their Recipe, Program and MTP descriptor directly.

GDN verification lowers directly in `Wave::lower`; workspace sizing evaluates
the original serial GEMM semaphore frame directly for mode-four projections.

Prompt planning retains request descriptors directly from the Work iterator
while totaling tokens and chunks. Decode builds only its attention sequences;
it does not stage a separate unused prompt request array.

Equal-length contexts compute the smallest chunk directly from the per-Request
CTA budget in one scan. Ragged contexts retain the original binary search.
Decode chunk-size search stops counting a candidate as soon as its CTA budget
is exceeded. It retains the original minimum, binary-search bounds and selected
chunk size; later Requests cannot make an over-budget candidate fit.
