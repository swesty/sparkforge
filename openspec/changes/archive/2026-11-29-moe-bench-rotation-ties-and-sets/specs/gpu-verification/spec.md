## ADDED Requirements

### Requirement: The MoE bench sets survive a tie at the routing cutoff

Before the MoE layer's bench sets are built, no unselected expert SHALL tie the last selected one at the routing cutoff. The layer fixture SHALL plant such a tie and give every tied expert a router row whose logit is exact and below every other, then read the selection again.

#### Scenario: A tie at the routing cutoff
- **WHEN** an unselected expert's logit ties the last selected one
- **THEN** its logit is lowered before the sets are built, and every set routes to its own experts

#### Scenario: The rotation without the lowering
- **WHEN** the tied experts are left as they are and one has a lower id than a set member
- **THEN** that set's routing check fails

### Requirement: Every MoE bench set is checked over sentinels

With `--bench`, after the timed launches and outside the timed region, each MoE layer bench set SHALL run once more over sentinels. Its outputs SHALL be set 0's bitwise and every counter 0, on the BF16, F9 and composed paths.

#### Scenario: A set that leaves its output unwritten
- **WHEN** a kernel skips its output write for one rotated set's experts
- **THEN** the layer row fails, naming that set
