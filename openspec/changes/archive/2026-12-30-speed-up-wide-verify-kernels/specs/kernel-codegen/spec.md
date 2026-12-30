## ADDED Requirements

### Requirement: The width-M GDN recurrence runs a pass's tokens in one launch

`gdn_recurrence_m<M>` SHALL run M tokens in order over one GDN layer, each as `gdn_recurrence` does from the state the token before it left,
and SHALL write each token's output row. It SHALL read and write the layer's FP32 state once per launch.

#### Scenario: Five tokens in one launch
- **WHEN** a width-5 launch runs from state S with no logged update to apply
- **THEN** its five output rows equal bitwise those of five chained `gdn_recurrence` launches from S, and the stored state is still S

### Requirement: The width-M GDN recurrence folds the accepted tokens of the pass before

`gdn_recurrence_m<M>` SHALL first apply the first `accepted` token updates in the layer's log to the state and store the result, where `accepted` is a count from
0 to 8 read from device memory. It SHALL then run its M tokens from that state and replace the log's first M entries. The log's layout SHALL NOT depend on M.

#### Scenario: Three of five tokens accepted
- **WHEN** a width-5 launch runs from state S with `accepted` 0, and a second width-5 launch runs with `accepted` 3
- **THEN** the state the second launch stores equals bitwise the state the third of five chained `gdn_recurrence` launches from S left

#### Scenario: Rounds of different widths
- **WHEN** a width-3 launch follows a width-8 launch of which seven tokens were accepted
- **THEN** the state it stores equals bitwise the state seven chained `gdn_recurrence` launches left

### Requirement: The logged recurrence updates can be applied alone

A plan with verify widths and a GDN layer SHALL generate `gdn_state_fold`, which applies the first `accepted` token updates of a layer's log to its state
in place, with the bits `gdn_recurrence_m<M>` gives that state, and changes nothing else.

#### Scenario: Leaving speculation
- **WHEN** `gdn_state_fold` runs with `accepted` 2 after a width-5 launch from state S
- **THEN** the state equals bitwise the one two chained `gdn_recurrence` launches from S left, and `gdn_recurrence` can continue from it

### Requirement: An MXFP8 width variant keeps extreme rows exact

An MXFP8 width variant, and the shared expert of the width-M MoE layer, SHALL give the M = 1 bits also for rows whose sums leave the range that f32
holds, whatever the other rows of the launch contain.

#### Scenario: One extreme row
- **WHEN** a width-5 projection runs with one activation row large enough that the M = 1 kernel sums it in f64, beside four ordinary rows
- **THEN** all five output rows equal their M = 1 outputs bitwise
