# Model memory

`ObjectMemory` owns physical model allocations and their version
pins. `RangeAllocator` and `AddressReservations` are the same range/ticket
mechanism for backing bytes, GPU VA domains and logical KV token domains.
Public Object lookup, pinning, release and relocation return `Missing` for absent or foreign IDs;
device access observations use that lookup before updating the Object's counters.
Logical reservations attach tickets to the allocator's sorted live ranges,
without a second copy of each reserved range. First-fit inserts at the gap
it finds; exact imports use the same allocation path bounded to that range.
Exclusions splice that same
ordered geometry before the first lease.
Devices own mapping, DMA and completion; Memory owns publication and reuse.
Live mappings keep backing busy until their device fences drain.
`copy_range` directly constructs a Move from the owner's retained regions;
allocation and device completion remain separate fallible operations. RAM
allocations take the shared `Kind` directly, without a numeric classification adapter.
Range statistics consume the sorted region and allocation tables in one
forward scan, including aligned free gaps, without retained counters or a
snapshot of the ledger.
`pinned` resolves an actual current lease, and
`begin_move_from_lease_within` exchanges the sole drained pin for a destination
reservation without an unpinned interval or access to another disk namespace.

`state` contains generic Version/Commit, including the accepted-prefix count
shared by model runtimes, model-declared Regions and bank projection. `state::kv`
owns one actual KV Object and private Request spans, using the existing broker
and original Object pins. It tracks pending appends without early Version
publication. It allocates no second page table, cache or transport. Metadata
capacity is explicitly caller-charged; it is not a fixed model batch size.
Writable projections retain an exclusive borrow directly; RAM pin handoffs
consume and return the original lease without another recovery owner.
CPU aliases use that same owner's live pin. After retirement releases the pin,
the retained physical range has no CPU alias, including through borrowed views.
Bank construction checks borrowed row geometry and initial selection without
scanning declared addresses; slot/range projections read the owner's metadata directly.
State transfers use `CopyOperands::chunks`, emitting each Restore mirror
immediately after its primary chunk.

Models own their schema decoding and provide opaque workspace sizes to the
snapshot API. `prefix` owns the one radix/snapshot path. `placement` holds migration policy
metadata; existing Moves keep both tiers charged through the provider fence.
Prefix saves reuse the full layout at the current consumed position. Snapshot
schema and Regions are prepared before the first map reservation and retained
while its MMU fence is pending; map polling does not regenerate them.
Shared identities, Request handles and range values come from `os/resources`.
No Model/kernel math, device polling or independent Request loop lives here.

Run the `kv_reservations` integration target and the scoped `memory::state`
Cargo tests through `os/Cargo.toml`, with output in mtp-build/cargo. CPU tests
exercise actual Object/lease/state metadata with simulated device fences.
Physical initialization, mapping/transfer visibility, activation and served
prefix reuse still need actual device/boot receipts and remain unfinished.

`heap::Heap` is the one coalescing byte heap over externally retained RAM
regions. It never obtains backing itself; the serving adapter adds original
ObjectMemory allocations on demand and retains each Object/pin in its own
charged header. Adjacent distinct Objects never coalesce. Alignment is per
allocation, not assumed from a model or chunk size. Run the `object_heap`
integration target for interior free-block reuse and in-place growth that
preserve live neighbours. Allocation and in-place growth use the same suffix
split and boundary-tag writer; coalescing stays within the original Object.
These CPU checks exercise this same public heap;
they do not qualify the privileged allocator adapter or a guest boot.

Placement and Move descriptions come from the shared resource interface;
Memory retains the allocator, pins, pending versions and commit/cancel checks.
Snapshot consumes shared exact Tickets/Completions without importing Engine.
A Move description grants no copy, MMU fence or publication by itself.

The existing role GlobalAlloc (bound in `server::text_binding`) is also the
backing for Rust IO Vec storage and smoltcp's owned TCP buffers. It obtains
regions through original ObjectMemory and retains their RamBuffer pins; there
is one heap, with its original initial-region policy. TCP/HTTP growth adds no
second allocator or untracked physical pool. The retained-byte census includes IO tables. Per-parse allocation deltas still
bound the original parse interval; neither figure is a model math measurement.

Expert RAM slots retain a page of sector padding per slot. Their payload offsets
and charged chunk sizes come from the same Sizing layout, so direct disk reads
can restore their edges without touching another slot's live payload. The tier
retains its adopted table layout for map, clock and usage queries; kept GPU
lookups borrow the map and clock together. Pool sizing charges the fixed minimum
prefix once before walking the variable slots. Random replacement skips absent
clock classes before sampling; filled pools go directly to released candidates.
Pinned and kept slots retain their existing exclusion and payload-size rules.

Each KV Object retains its sampled heat beside cumulative access counts, ending
with that Object. Counter records use the policy ABI's `Counts` directly.
The loaded placement hook chooses Block targets from these facts; Memory
reserves and publishes only the requested Move at its fences.
Demand-block Moves keep the sole original Mapping pin while
reserving destination bytes; the serialized Instance owner excludes work and
admission until COPY, same-VA remap and temporary-alias retirement complete.
Request pins on the pool heads remain intact, and those heads are not moved.

A warm Image may pass unclaimed VRAM extents with opaque source metadata.
These bytes have no allocation privilege. The first overlapping allocation,
import or Move reservation invalidates their saved origin before any writer
can use the grant. Image admission must still acquire its normal extents.
