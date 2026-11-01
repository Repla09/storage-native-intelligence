# Analyses added after primary result inspection

The primary strict metric and original predictions remain unchanged.

Inspection of the unmodified 0.6B outputs showed JSON wrapped in Markdown fences,
and inspection of 1.7B outputs showed citation spacing differences. A zero strict
score therefore cannot be interpreted as an inability to read or reason.

We add an explicitly **post-hoc, exploratory** format-only postprocessor that
extracts the first JSON object with action/input fields, removes extra fields,
normalizes action casing and normalizes existing citation brackets/spacing.
It may convert `(C1)` to `[C1]`, but never inserts a source ID absent from the
output, changes an action's meaning, invents a value or consults target labels.
It is applied uniformly to all saved model outputs and requires no new inference
or training. The report includes these alternative scores rather than presenting
format artifacts as a scientific advance.

The value-only column of the source-ID diagnostic also uses this cleanup before
ignoring citations. Its strict value-plus-citation metric remains the original
unrepaired metric. Neither analysis is claimed to have been preregistered.

After observing the eight-record reader result, we also execute a query-blind
control that always returns the first stored value. Its reconstructed test worlds
must match the original evaluation's SHA-256 exactly. This is reported as an
exploratory control and does not alter any trained model or primary score.
