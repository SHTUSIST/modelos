# Proposal: one sentence for the paper — the model's state outlives every kernel

Status: a proposal for the repository owner. It changes no code and no paper text. Whether the sentence goes into the paper is the owner's decision (AGENTS.md: the story and the claims change only with the operator's consent).

**Note from huyp (co-author):** huyp finds this point very interesting and hopes the owner will consider putting it in the paper. This proposal recommends it strongly.

## The sentence

> In a conventional OS, the kernel outlives every process. In ModelOS, the model's state outlives every kernel.

## Why it fits this paper

The frozen story names three differences: more actions, cheaper decisions and global scope (`docs/osdi/story.md`, section 3.5). The sentence is an extension of **cheaper decisions**, not a new thesis: it says what a decision is allowed to change while the served model keeps running.

- In Linux the GPU driver, the CUDA context and the resource-manager objects are owned by a kernel that must stay fixed while engines come and go. Engine-level systems that keep weights and KV alive across an engine restart (Dynamo fast recovery, RSInfer, SwiftReboot; see `docs/proposals/live-replace.md`, section 8.3) all keep the NVIDIA driver and the CUDA context fixed. In those systems the kernel still outlives the model's state.
- ModelOS is the GPU's only GSP-RM client and the only writer of every GPU command. After bootstrap, the device state it depends on is a small set of device facts (queue and channel positions, handles, physical ranges), not a host-side resource-manager object graph (`docs/proposals/live-replace.md`, sections 1 and 8.8). The weights, the KV and the firmware context live in VRAM and on the GPU, not in the kernel.
- Therefore the kernel — including its GPU driver, memory manager and page tables — can be the short-lived part, and the model's state the long-lived part. This inverts the usual lifetime order of an OS.

## What already supports it, and what does not yet

Please check each item below before relying on it; the authors of this proposal have not run anything on a GPU for it.

- Supported in this repository: the 2026-11-01 kexec experiments kept the GPU data plane (weights, code, KV in GPU memory) across a kernel switch (`results/archive/experiments/gpu-kexec/runs/resident/README.md`), but "RM control-plane adoption remains unimplemented" there.
- Host-side step: #157 lets `os/gpu` resume a booted GSP queue and its channels from recorded cursors (open, changes requested).
- Not yet shown: a GPU run in which a new ModelOS image re-binds the live GSP queue at carried positions and the served session continues from the same token. This is stage 5 of `docs/proposals/live-replace.md`. The weakest link is whether the firmware accepts control messages from a new image at carried queue positions; a re-bind probe of about 5 GPU minutes (no image change) tests it.

## A demonstration that would make the sentence memorable

The model being served rewrites the GPU driver beneath it, ModelOS replaces itself in place, and the session continues from the same token. This needs the KV of live sessions to cross the replacement (see the KV note added to `docs/proposals/live-replace.md`).

## Request to the maintainer's agent

1. Check whether the sentence is true for ModelOS as built today, using the evidence above; say which part is shown and which part is still a plan.
2. Bring the sentence to the owner as a candidate extension of "cheaper decisions". Do not edit `docs/osdi/` without the owner's consent.
