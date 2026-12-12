# Music Stem Mixer review tickets

Fix the release blockers first. Run the real-song evaluation before tuning defaults or adding presets for specific production styles.

## Release blockers

### MSM-01 [P0] Exclude reference audio from the stem mix

**Status:** Done — 2026-12-12.

A reference WAV inside the input directory is discovered as a stem and mixed into the output.

**Acceptance criteria**

Filter `--reference` out of the stem list by file identity. Cover relative paths and aliases where supported, report when filtering leaves no stems, and test both rendering and `--analyze-only`.

### MSM-02 [P0] Reject non-finite settings and refuse to export non-finite audio

A YAML `.nan` bus gain passed validation and made every sample in a synthetic render non-finite.

**Acceptance criteria**

Reject NaN and infinities across numeric settings with field-specific messages. Check the final buffer before writing and add regressions for invalid gain and invalid rendered samples.

## Release preparation

### MSM-03 [P1] Review and land the current local mixer improvements

**Status:** Done — 2026-12-12.

The review passed 47 tests against a working tree with pending mixer, test, preset, and guide changes.

**Acceptance criteria**

Review the intended diff, verify the shipped presets and test suite, and land the intended changes through Git. Check local tooling files separately before including them.

### MSM-04 [P1] Keep generated mixes out of subsequent stem scans

A mix exported inside the input directory can be picked up as a stem on rerender or when rendering to a different filename.

**Acceptance criteria**

Define and document a rerender-safe output policy. Cover same-path rerenders, multiple exports with different names, and protection against overwriting source audio. Preserve legitimate stems with similar names.

### MSM-05 [P1] Include external de-esser fallback warnings in the render report

A plugin fallback appends a stem diagnostic after the mixer has collected its initial diagnostics.

**Acceptance criteria**

Show the stem and fallback reason in the final report exactly once. Test missing paths and failed plugin loads without requiring a third-party plugin.

### MSM-06 [P1] Distinguish suggested and applied reference tonal correction

Report mode can print a nonzero `applied_delta` even though it leaves the mix unchanged.

**Acceptance criteria**

Report the calculated suggestion and actual correction separately. Test report and apply modes, including clamping.

### MSM-07 [P1] Preserve float32 audio and benchmark full-song rendering

Built-in de-essing can promote vocal buffers and the master mix to float64, increasing memory use beyond the guide's estimate.

**Acceptance criteria**

Keep stored audio buffers in float32 while retaining higher-precision calculations where needed. Verify dtype and audio tolerances. Record wall time and peak memory for a representative full-length mix and update the guide with measured results.

### MSM-08 [P1] Run the mixer test suite in GitHub Actions

The repository has no automated test workflow.

**Acceptance criteria**

Install requirements and run `python -m unittest discover -s tests -v` on pushes and pull requests. Include Windows and Linux with a documented supported Python version. Keep fixtures synthetic so CI needs no local WAVs or plugins.

### MSM-09 [P1] Build a real-song listening and regression suite

Synthetic tests verify processing mechanics. The review had no real stems for an audio quality assessment.

**Acceptance criteria**

Evaluate at least five rights-cleared or local songs covering sparse, acoustic, rock, electronic, and dense arrangements. Compare to source mixes at matched loudness and record listening notes, LUFS, peaks, render time, and peak memory.

## Follow-up improvements

### MSM-10 [P2] Reject duplicate multiband crossover frequencies

The sortedness check accepts equal adjacent cutoffs despite the strictly ascending requirement.

**Acceptance criteria**

Validate each cutoff and reject adjacent duplicates and descending values with a clear message. Add tests for duplicates and a valid ascending list.

### MSM-11 [P2] Report malformed YAML configuration with actionable CLI errors

Wrong-shaped sections can produce Python exceptions during normalization or validation.

**Acceptance criteria**

Check section and entry types before normalization and surface YAML parse errors and invalid fields with the relevant path. Test representative wrong-shaped input and preserve supported legacy aliases and sparse presets.

### MSM-12 [P2] Tune default presets using real-song listening results

Default compression, de-essing, and balance settings need to be evaluated across arrangements.

**Acceptance criteria**

Use the listening suite to identify repeatable problems, compare targeted changes at matched loudness, and document the defaults and tradeoffs supported by the results.

### MSM-13 [P2] Evaluate true-peak limiting for exported mixes

The limiter operates on sample peaks, which leaves inter-sample peaks unmeasured.

**Acceptance criteria**

Measure oversampled peaks on real mixes and a deterministic stress signal. Document whether an optional true-peak mode is warranted, along with its accuracy, audio impact, and processing cost.

### MSM-14 [P2] Evaluate and constrain gain on very quiet material

RMS normalization can apply large boosts to quiet buses just above the silence threshold, including noise-heavy material.

**Acceptance criteria**

Measure gain and listen to quiet music, quiet tails, and noise-heavy stems. If the results call for a cap or gating change, preserve intentional dynamics and report when the gain restriction is used.

## Longer-term roadmap

### MSM-15 [P3] Add listening-tested presets for distinct production styles

The shipped presets primarily cover headroom and de-esser behavior.

**Acceptance criteria**

Use the real-song evaluation to decide which styles need different settings. Ship only presets with repeatable benefits and document suitable material and tradeoffs.

### MSM-16 [P3] Split the mixer into focused Python modules

The CLI, configuration, DSP, rendering, and reporting share one large Python file.

**Acceptance criteria**

Extract coherent modules in small steps. Preserve the documented CLI and supported configuration behavior and run the suite after each extraction.

### MSM-17 [P3] Add a graphical mixer interface with drag-and-drop stem loading

The current workflow requires running the CLI and editing YAML.

**Acceptance criteria**

Build a small front end over the existing mixer for loading stems, selecting a preset and output path, rendering, and viewing errors and progress. Keep the CLI workflow available.

### MSM-18 [P3] Support manual role overrides and per-stem gain

Filename detection can misclassify stems and role-level controls cannot adjust one stem within a bus.

**Acceptance criteria**

Let users set a role and gain for an individual stem through the mixer configuration. Show overrides in the report and define how per-stem gain interacts with bus normalization.

### MSM-19 [P3] Add level-matched before-and-after audio previews

Users need an easy way to hear what the processing changes before choosing a preset or exporting.

**Acceptance criteria**

Provide a clearly defined unprocessed baseline and a processed preview of the same excerpt, with level matching and a way to switch between them.

### MSM-20 [P3] Package a standalone Windows application

Windows users currently need a Python environment and installed dependencies.

**Acceptance criteria**

Produce a versioned Windows build and verify installation, analysis, and rendering on a clean Windows system. Document optional plugin setup and any distribution limitations.
