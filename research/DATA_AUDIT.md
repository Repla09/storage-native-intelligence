# Dataset audit before held-out evaluation

The initial audit found one identical arithmetic/calculator state across splits:
`test-0011` ("What is 72*3+4?", with the verified calculator value 220).
It was detected by an automated prompt-identity check before any held-out model
evaluation. The test generator now redraws an overlapping test prompt from the
same category/partition, using the existing deterministic RNG stream.

The training, validation and distillation datasets are unchanged. Test labels
were not changed in response to a model prediction. Generator version 2 and the
new test hash are recorded in the manifest; the original frozen version remains
in Git commit `da20f53`. This is a data-integrity correction to the protocol,
not a test-result-based hyperparameter change.

Generator version 3 adds the separately declared source-ID permutation diagnostic.
All four primary split hashes remain identical to version 2. See protocol
addendum 4 for the diagnostic's timing, motivation and interpretation.
