---
name: Feature request
about: Suggest an improvement aligned with Yttrium's quality-first exact-routing design
title: "[Feature]: "
labels: enhancement
assignees: ""
---

## Problem Statement
What workflow or limitation would this solve?

## Proposed Solution
Describe the behavior, CLI flag, gateway endpoint, or UI change you have in mind.

## Quality-First Compatibility Check
- [ ] Preserves 100% exact MoE routing (no expert skipping or deferral)
- [ ] Preserves native GGUF weights and exact full-history KV cache
- [ ] Does not weaken loopback / DPAPI / Origin `403` security defaults

## Alternatives Considered
Any workarounds or alternative designs you already tried.
