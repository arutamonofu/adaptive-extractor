#!/usr/bin/env python
"""Patch for DSPy MIPROv2 zero-shot optimization support.

This script patches the DSPy MIPROv2 optimizer to properly support zero-shot
optimization (max_bootstrapped_demos=0, max_labeled_demos=0).

Bugs fixed:
1. utils.py: randint(1, 0) error when max_bootstrapped_demos=0
2. mipro_optimizer_v2.py: Constants override zero values (3 instead of 0)
3. mipro_optimizer_v2.py: Demos not cleared from predictors after compilation

Issue: https://github.com/stanfordnlp/dspy/issues/9039
"""

import sys
from pathlib import Path


def patch_dspy_utils():
    """Patch utils.py to handle max_bootstrapped_demos=0 without randint error."""

    # Find DSPy installation
    import dspy
    dspy_dir = Path(dspy.__file__).parent
    utils_path = dspy_dir / "teleprompt" / "utils.py"

    print(f"Patching DSPy utils.py at: {utils_path}")

    # Read the original file
    with open(utils_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Check if already patched with the corrected version
    if "# PATCHED CORRECTED: Handle max_bootstrapped_demos=0 and max_labeled_demos > 0 correctly" in content:
        print("✓ utils.py already patched with corrected version!")
        return True

    # New corrected code
    new_code = """        else:
            # shuffled few-shot
            # PATCHED: Handle zero-shot case (max_bootstrapped_demos=0) to avoid randint(1, 0) error
            # PATCHED CORRECTED: Handle max_bootstrapped_demos=0 and max_labeled_demos > 0 correctly
            rng.shuffle(trainset_copy)

            if max_bootstrapped_demos <= 0:
                size = 0
            else:
                size = rng.randint(min_num_samples, max_bootstrapped_demos)

            if size == 0 and max_labeled_demos <= 0:
                # Zero-shot: skip bootstrap, use empty demos
                program2 = student.reset_copy()
            else:
                teleprompter = BootstrapFewShot(
                    metric=metric,
                    max_errors=max_errors,
                    metric_threshold=metric_threshold,
                    max_bootstrapped_demos=size,
                    max_labeled_demos=max_labeled_demos,
                    teacher_settings=teacher_settings,
                    max_rounds=max_rounds,
                )

                program2 = teleprompter.compile(
                    student,
                    teacher=teacher,
                    trainset=trainset_copy,
                )"""

    # We will try to replace either the old patch pattern or the original DSPy pattern
    old_patched_code = """        else:
            # shuffled few-shot
            # PATCHED: Handle zero-shot case (max_bootstrapped_demos=0) to avoid randint(1, 0) error
            rng.shuffle(trainset_copy)

            if max_bootstrapped_demos <= 0:
                # Zero-shot: skip bootstrap, use empty demos
                program2 = student.reset_copy()
            else:
                size = rng.randint(min_num_samples, max_bootstrapped_demos)

                teleprompter = BootstrapFewShot(
                    metric=metric,
                    max_errors=max_errors,
                    metric_threshold=metric_threshold,
                    max_bootstrapped_demos=size,
                    max_labeled_demos=max_labeled_demos,
                    teacher_settings=teacher_settings,
                    max_rounds=max_rounds,
                )

                program2 = teleprompter.compile(
                    student,
                    teacher=teacher,
                    trainset=trainset_copy,
                )"""

    original_code = """        else:
            # shuffled few-shot
            rng.shuffle(trainset_copy)
            size = rng.randint(min_num_samples, max_bootstrapped_demos)

            teleprompter = BootstrapFewShot(
                metric=metric,
                max_errors=max_errors,
                metric_threshold=metric_threshold,
                max_bootstrapped_demos=size,
                max_labeled_demos=max_labeled_demos,
                teacher_settings=teacher_settings,
                max_rounds=max_rounds,
            )

            program2 = teleprompter.compile(
                student,
                teacher=teacher,
                trainset=trainset_copy,
            )"""

    if old_patched_code in content:
        print("Found old patched code in utils.py. Replacing with corrected patch...")
        patched_content = content.replace(old_patched_code, new_code)
    elif original_code in content:
        print("Found original code in utils.py. Replacing with corrected patch...")
        patched_content = content.replace(original_code, new_code)
    else:
        print("✗ Could not find the code section to patch in utils.py!")
        print("The DSPy version may have changed or has an unrecognized patch state.")
        return False

    # Write the patched file
    with open(utils_path, "w", encoding="utf-8") as f:
        f.write(patched_content)

    print("✓ Successfully patched DSPy utils.py!")
    print("\nChanges made:")
    print("  - Handled max_bootstrapped_demos=0 correctly when max_labeled_demos > 0")
    print("  - Prevents randint(1, 0) error and retains labeled few-shot demos")

    return True


def patch_mipro_optimizer():
    """Patch mipro_optimizer_v2.py to:
    1. Clear demos from predictors for zero-shot mode
    2. Pass actual parameter values instead of constants
    """

    # Find DSPy installation
    import dspy
    dspy_dir = Path(dspy.__file__).parent
    mipro_path = dspy_dir / "teleprompt" / "mipro_optimizer_v2.py"

    print(f"\nPatching DSPy mipro_optimizer_v2.py at: {mipro_path}")

    # Read the original file
    with open(mipro_path, "r", encoding="utf-8") as f:
        content = f.read()

    marker_1 = "# PATCHED: Clear demos from predictors to ensure true zero-shot mode"
    marker_2 = "# PATCHED: Pass actual parameter values instead of constants for zero-shot support"
    if marker_1 in content and marker_2 in content:
        print("✓ mipro_optimizer_v2.py already patched!")
        return True

    patched_count = 0
    modified = False

    # Patch 1: Clear demos from predictors for zero-shot mode
    old_code_1 = """        # If zero-shot, discard demos
        if zeroshot_opt:
            demo_candidates = None"""

    new_code_1 = """        # If zero-shot, discard demos
        if zeroshot_opt:
            demo_candidates = None
            # PATCHED: Clear demos from predictors to ensure true zero-shot mode
            for i, predictor in enumerate(program.predictors()):
                predictor.demos = []"""

    if marker_1 in content:
        print("  - Clearing of predictor.demos already patched")
        patched_count += 1
    elif old_code_1 not in content:
        print("✗ Could not find code section to patch (clearing demos)!")
    else:
        content = content.replace(old_code_1, new_code_1)
        print("  - Added clearing of predictor.demos for zero-shot mode")
        patched_count += 1
        modified = True

    # Patch 2: Pass actual parameter values instead of constants
    old_code_2 = """            max_labeled_demos=(LABELED_FEWSHOT_EXAMPLES_IN_CONTEXT if zeroshot else max_labeled_demos),
            max_bootstrapped_demos=(
                BOOTSTRAPPED_FEWSHOT_EXAMPLES_IN_CONTEXT if zeroshot else max_bootstrapped_demos
            ),"""

    new_code_2 = """        # PATCHED: Pass actual parameter values instead of constants for zero-shot support
        max_labeled_demos=max_labeled_demos,
        max_bootstrapped_demos=max_bootstrapped_demos,"""

    if marker_2 in content:
        print("  - Actual parameter values already patched")
        patched_count += 1
    elif old_code_2 not in content:
        print("✗ Could not find code section to patch (constants override)!")
    else:
        content = content.replace(old_code_2, new_code_2)
        print("  - Pass actual max_bootstrapped_demos/max_labeled_demos values")
        patched_count += 1
        modified = True

    if patched_count == 0:
        print("✗ No patches applied to mipro_optimizer_v2.py!")
        print("The DSPy version may have changed.")
        return False

    if modified:
        with open(mipro_path, "w", encoding="utf-8") as f:
            f.write(content)

    print("✓ Successfully patched DSPy mipro_optimizer_v2.py!")
    print(f"\nChanges made: {patched_count}/2")

    return patched_count == 2


def patch_grounded_proposer():
    """Patch grounded_proposer.py to allow non-augmented (labeled only) examples."""
    import dspy
    dspy_dir = Path(dspy.__file__).parent
    proposer_path = dspy_dir / "propose" / "grounded_proposer.py"

    print(f"\nPatching DSPy grounded_proposer.py at: {proposer_path}")

    # Read the original file
    with open(proposer_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Check if already patched
    if "# PATCHED: Allow both bootstrapped (augmented) and hand-labeled examples" in content:
        print("✓ grounded_proposer.py already patched!")
        return True

    old_code = """        def gather_examples_from_sets(candidate_sets, max_examples):
            \"\"\"Helper function to gather up to augmented examples from given sets.\"\"\"
            count = 0
            for candidate_set in candidate_sets:
                for example in candidate_set:
                    if "augmented" in example.keys():
                        fields_to_use = get_signature(program.predictors()[pred_i]).fields
                        yield create_example_string(fields_to_use, example)
                        count += 1
                        if count >= max_examples:
                            return"""

    new_code = """        def gather_examples_from_sets(candidate_sets, max_examples):
            \"\"\"Helper function to gather up to augmented examples from given sets.\"\"\"
            count = 0
            for candidate_set in candidate_sets:
                for example in candidate_set:
                    # PATCHED: Allow both bootstrapped (augmented) and hand-labeled examples
                    if "augmented" in example.keys() or True:
                        fields_to_use = get_signature(program.predictors()[pred_i]).fields
                        yield create_example_string(fields_to_use, example)
                        count += 1
                        if count >= max_examples:
                            return"""

    if old_code not in content:
        print("✗ Could not find code section to patch in grounded_proposer.py!")
        return False

    patched_content = content.replace(old_code, new_code)

    # Write the patched file
    with open(proposer_path, "w", encoding="utf-8") as f:
        f.write(patched_content)

    print("✓ Successfully patched DSPy grounded_proposer.py!")
    return True


def main():
    """Run all patches."""
    print("=" * 60)
    print("DSPy MIPROv2 Zero-Shot & Labeled-Only Optimization Patch")
    print("=" * 60)

    success = True

    # Patch utils.py
    if not patch_dspy_utils():
        success = False

    # Patch mipro_optimizer_v2.py
    if not patch_mipro_optimizer():
        success = False

    # Patch grounded_proposer.py
    if not patch_grounded_proposer():
        success = False

    print("\n" + "=" * 60)
    if success:
        print("✓ All patches applied successfully!")
        print("\nZero-shot and Labeled-only optimization is now supported:")
        print("  - max_bootstrapped_demos: 0")
        print("  - max_labeled_demos: >= 0")
    else:
        print("✗ Some patches failed to apply.")
        print("Check the DSPy version and try again.")
    print("=" * 60)

    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

