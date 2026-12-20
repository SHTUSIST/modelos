# Image activation

`Activation::open` owns the selected Image reader and metadata. Graph admission
reads its locator and directory before the retained metadata/module suffix;
disposable weight payloads stay on disk for Body's bounded stream. Body, Upload,
Code, Resources and Acceptance retain that Image and Instance through the
original DiskDevice/Move, MMU and GPU Steps. Failures retain their exact owners;
no timeout grants release or reset. A failed cold wake before Resources gives
its original stages to Retained so a peer can use the activation pipeline.
Graph wakes use this path only before any disk/GPU Step or Code owner exists;
partial bank mappings retire through their original MMU fences before retry.

The serialized owner records one lifecycle observation at Ready or Retained.
It scopes existing data Op occupancy and submit intervals to that Instance,
and records MMU Op wall time and its overlapping invalidate/fence waits.
Initial activations are identified separately from wakes. These stage sums
overlap and are not an additive partition; `eval/perf.py` exports the samples
and per-cycle profiles from the retained log into `perf-done.json`.

`Resident` holds the same stages after binding and while their pipeline waits
for room. `Retained` keeps these owners in one table; wake transfers the Resident
itself back to the pipeline. One Down state selects draining, pressure park,
RAM eviction or retirement. Code admits both formats from its one module and
RAM layout, then allocates from those same asks and metadata offsets. A parked
Code reuses the retained native model layout when binding its new tensor views.
These types live in `engine::image_activation`. The serialized owner pass advances them; `bind_image` hands
only the original fenced Binding to the registered Engine. Moving handles does
not transfer or release their resource pins.

VRAM floor accounting walks the retained mappings and non-KV slots directly.
Aliases of the same Object count once, without allocating a temporary list in
each serving pass or during cold resource admission.

`owner` holds the same directory/body/upload/code/resources/acceptance stage
machine for both catalogue startup and queued runtime creation. Body retains
its bank placement and mappings; the pipeline keeps prefix-medium binding.
Body construction/retirement, Upload construction/polling and Code construction/
resume each have one entry for both formats; format projection supplies their
parts, mapped banks and Program lists. Every stage snapshots its exact ordered
asks at the initial room check; Acceptance includes its aligned RAM argument
frame and device workspace; each ask counts its own Object record. A shortage
retains that same stage before either allocation; suspension and retry carry that same plan instead
of reconstructing it from the stage name. First admission and suspended retry
use the owner's same shortage query, including Upload's peer-reclaim decision.
All stages borrow Body directly. It supplies one program payload view for
both Image formats, and cache placement and upload use its retained cache state.
Code prepares its immutable module storage beside tensor DMA, then binds the
current fenced tensor views through one entry on first activation and wake.
The charged frame retains those views without a second parts handoff.
Read records, native Program entries and cached device demand share Body's
charged metadata frame. A graph model binding parses and retains its Program
list once, including callable imports; Body and the Linux adapter borrow it.
Code and placement reuse that list, the module layout and allocation asks.
Execution sizing is retained beside device demand for room retries and
Acceptance. Body batches bank and staging PTE preparation before waiting on
the original MMU fences, then begins reading streamed banks. Residency uses
the shared SlotStep to fence pending maps together; failed partial placement
drains those maps and retires every reserved slot before releasing its frame.
RAM admission includes the shared metadata layout; graph activation reserves
no second Program array. The original owners retain storage through the last reader.
Both parsed formats transfer through `Activation::take_parts`; their registered
Instance and source reader have one handoff. Binding moves the completed stage
owners directly into Resident before the same owner advances the catalogue.
Code and Resources borrow Body's Step and Mover directly for node submission.
Each stage prepares its allocations in its constructor and advances them in its
poll entry, retaining the same partial owner on failure.
The owner reads retained stage identity and geometry directly; fence-bearing
accessors still qualify mappings, uploaded modules and completed bindings.
Upload and retained state write each Move's COPY operands into their charged
descriptor storage before appending nodes.
The retained lifecycle maps and publishes the model's RamTier directly, with
no Body forwarding port. Park and restore each append one listed state Move;
the original span layout still governs exact copy sizes and unmapping. Room
readiness belongs to the saved allocation plan across suspension and wake.
The pending wait and Suspension name the same Stage that drives the pipeline;
there is no second set of wait-site identities. Starting peer reclaim still
saves the room plan and yields the quiet pipeline. Overdue waiting deadlines
allow dynamic VRAM donors to close admission and drain accepted Requests even
within their floor; explicit shares retain their existing protection. Each
suspension records its stage, preceding/free records, allocation count,
RAM/VRAM asks and free bytes, and waiting deadline in `ROLE_IMAGE wait_room`.
Engine boot
retains disk/System/GPU startup and passes their original ports into it. The
callback runs every stage each pass in dependency order (`f0babd42`), so a
stage whose input the one before it just finished starts in the same pass;
completion is the fenced activation Step id the Instance receives.

Body RAM admission uses the same ordered Room plan for both formats, including
catalogue activation and cold wake. A shortage suspends the original Body,
reader, read-table frame, channel and placement ticket in Resident; another
fitting Image may proceed. No byte-only admission or pre-read reader return
creates a second deferred activation. Native staging reserves the exact pieces
and initializes their original read records before the first disk read and
channel handoff. Admission and transfer share that table; no second backing
list or per-read source-plan walk remains. Graph placement precedes its reads;
retained arenas keep their largest-first order, and disposable VRAM
sources use up to two RAM pieces sized once for the largest Image piece. Their
backing and GPU mappings are reused across reads; only a real COPY fence hands
a slot to the next payload, and the final COPY retires both staging mappings.

Native activation uses the Instance's share and the existing fenced reclaim
path for weight and rotary targets. Sector-aligned RAM payloads reuse their
original fenced staging Objects as contiguous GPU mappings, without a second
RAM target or RAM-to-RAM COPY. Code sizes its tensor table from those actual
mappings. Unaligned payloads retain their copy into aligned targets.
Only new target allocations ask for room before consuming the channel. On RAM refusal or insufficient
VRAM, the same retained table can pressure-park an idle native Instance. It
excludes live Requests, prefix transfers, existing placement and growth. That
park retires Code and Resources instead of allocating a retained-state RAM
backup, then returns the immutable Body to its original Image reader. Prefix
frames drain through Memory's original retirement before their RAM is freed.
Ordinary unpressured park retains its existing fast wake path. Graph pressure
placement remains with the graph lifecycle work; this is not yet the full
heterogeneous headline scene.

`Activation::fork` creates a fresh charged metadata frame over an admitted
Image. It independently pins the immutable source and metadata backings and
lends a `disk::Reader` port over the same opened device. Body, GPU mappings,
channel, Code, Resources and Acceptance are created independently; no runtime
binding or Ready state is inherited. The runtime dispatcher feeds this source
into the original activation stages. A creation operation reports Ready only
after those stages bind its own completed Acceptance. Its first guest run is
still required to qualify physical runtime copies.

The public handoff is `bind_image_activation`. Engine publishes its registered
Instance Ready only after acceptance and initialization fences. The executable
supplies one `model::activation::Factory`; model-private contexts and arguments
stay in the model crate. Resources charges their declared extents without
naming an architecture.

Dependencies are Memory, Space/page tables, Channels, Step, immutable Image
views and OS model traits. ModelDisk binds all negotiated virtio queues and
DMAs directly into final pinned RAM. ReadLanes retains each read's Move and
sector-padding completion for ordinary Body loads, cache fills and runtime
reads. Body lends its original activation Step and source pins, retaining the
Image load plan and staging; Step owns the only seal state. Body splits weights
at hardware leaf-table boundaries. Upload maps each source only after its exact disk Step drains,
then copies that piece through its original CE/channel while Body reads later
pieces. An independent COPY context is borrowed only for an actual Move and
returned when that Move drains; an open or suspended activation retains its
compute context without occupying the COPY pool. One drained Step and `clear_prepared` permit command/signal reuse;
source mappings and buffers stay pinned. GPU IDs follow the entire reserved disk
ID range. Neither partial source data nor partial VRAM coverage can reach Ready.

One `disk_io_complete` record follows all Body read fences. It contains logical
transfer bytes (including caller sector padding), first accepted and last fenced
owner-clock instants, their interval and the sum of read-Step intervals. The
window includes owner scheduling and preparation between reads, excludes earlier
tokenizer parsing and later ELF validation. Upload separately records bytes,
first-post/final-fence instants and how many CE posts found a disk Move still
outstanding. That is an ownership overlap observation, not proof that both
hardware engines were busy simultaneously. Records are never gates.

Parking drains the idle runtime and retires GPU allocations in dependency order.
Body retains its charged pinned RAM within budget; reactivation validates the
same Object versions and rebuilds GPU state. Only actual allocation pressure
reclaims duplicate native upload sources, then a drained parked Body if needed.
A Body missing reclaimed sources returns its original reader for disk reload.
RAM reactivation emits no new disk-read record. A device failure resets the
Instance: its Step is abandoned, its Requests are cancelled and drained, and
the same pressure park releases its device state, so the next Request wakes it
from its Image.

Test scoped Image/Program CPU cases and the freestanding role target; fixtures
emulate device completions. Existing guest records qualify Native disk and RAM
park cycles and both Qwen sizes on their recorded artifacts. New MQ and operand
publication and piecewise upload need their own physical first use. Flash binding and pressure
fallback remain unqualified; CPU cases do not establish device DMA.

Image's retirement owner unmaps each allocation (`Mapped::unmap`) and waits
on its MMU fence, then returns the VA and finally its backing; MMU uncertainty
retains every original capability.

Resources selects the cold KV layout and backing tier once alongside its
shader-local geometry. The same StateRequirements supplies the RAM/VRAM room
query, budget charge and actual allocation; Owner passes only retained capacity
and pending demand. A RAM KV waits with the complete Resources asks, without an
earlier separate RAM reservation. Optional larger cold pools and already held
growth backing retain their original fallback and ownership.

For token-capacity growth, `ReservedState` holds already-charged original KV
backing before old users drain. `Resources::new_for_tokens` consumes that same
capability after handoff checks, then uses the normal mapping/initialization
Steps. Failure retains the backing with its existing owner. Merely reserving
bytes never initializes a pool or makes an Instance Ready.

Native park now retains the same immutable module VRAM objects, mappings/VA,
relocated source and original Uploaded capability. Acceptance, state and weight
mappings retire normally. Their old model view is hidden before weight retirement;
wake binds fresh tensor mappings into the same private metadata frame and hands
the current tensor upload's actual drained channel to new Resources. Its serial
follows both uploads; no synthetic code-upload fence is created. This retains
module VRAM while parked (reported separately as resident_code_objects/bytes),
not weights or KV. Unload retires everything, and pressure eviction retires the
parked Code before its Body/payload can be released. Graph park is unchanged.

For an ordinary native idle park, Resources now saves shader-local, KV and
native-device metadata bytes to an Image-owned RAM Object with the original
CE/Step. Only its actual completion permits releasing those VRAM allocations.
Original templates/registry, windows and coherent host arenas remain charged;
old model/broker/tensor views end before retirement. Wake maps fresh VRAM and
copies the retained bytes back, then attaches fresh Model views after that
actual restore Step. It neither rebuilds entries nor zero-initializes the pool.
The logical broker starts empty because park permits no live Requests; prefix
Snapshots retain their own Versions independently. Capacity growth keeps the
original reserved-new-state path. Graph placement is unchanged.

The RAM state Object and its mapping stay owned by the same Resources across
repeated parks/wakes (also while Ready), and are overwritten only after the
next idle detach. They are additional real RAM cost, reported by
retained_state_ram_bytes; not a second tier/cache/runtime. Unload and actual
pressure eviction retire Resources and this RAM before Code/Body. Save/restore
state_copy records require actual Step completion; their wall includes owner
polling/backpressure, not only device time. Host fixtures emulate copies/fences;
physical wake still needs its own served output and stage receipt.

Large argument frames reserve matching physical and virtual alignment from
PageTables' backing geometry. Large leaves cover the frame body and small
leaves cover its tail; small frames keep page alignment. This also covers
Flash's command and template spans in that frame, without separate descriptor
source and destination Objects.
First-touch input aliases start at the backing-aligned page containing their
declared input, preserving large leaves for the body. The model still receives
only its exact input subrange; the same Object and replay/unmap fences own it.

Fixed preparation hands its template aliases and independent slots directly to
the model. Qwen declares no additional Acceptance command staging: its compiler
retains only driver windows and shader-local geometry, and recording/binding
borrow descriptors, push words, signals and timestamps from the leased slot.
Acceptance retains only the argument frame, workspace and channel, listing
those mappings beside the original preparation mappings. Acceptance calculates
its metadata offsets and workspace ask before room admission, then passes the
same layout into allocation without deriving it again. A room wait constructs
no partial Acceptance; allocation failures keep the original partial owner.
Acceptance borrows the resource mappings directly and initializes preparation
once after its MMU fences; completion or failure ends that binding attempt.
Flash records into
its argument frame's preparation slot; its timestamp reports occupy the same
slot's charged extra span. Driver windows and shader-local geometry pass
directly to the binding, without a second set of command Objects.

## Native weights across a warm image change

After the owner drains, it can export both fenced native payloads from each
resident Instance. The handoff carries ten u64 words per extent. They name the
disk ordinal, partition sector and size, bank number, payload offset and size,
offset within that bank, owning Instance, physical VRAM address and length.
The ordinal is meaningful only for the same attached, unchanged read-only
disks. An admitted training job disables export for that boot.

Import happens after heap setup and before the new GPU owner can write VRAM.
The allocator discards a candidate as soon as a new allocation, import or
Move destination overlaps it. Freeing that grant cannot restore provenance.
Body recomputes the two placement requests before issuing reads. Only an
exact match of both disk sources and all fresh VRAM grants in order skips
staging and copying. A mismatch releases the fresh grants and uses the normal
disk path. Graph Images, mixed-tier placements and partially drained uploads
are ineligible. Upload maps the new grants through the usual MMU fences.
The log reports hit and miss counts per warm admission attempt.
