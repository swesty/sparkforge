## ADDED Requirements

### Requirement: The chunk PLE row copy is checked against the host

`verify` SHALL compare the PLE rows a prompt chunk copies from a resident table with the host `PleHash` rows in the
host gather's layout, byte for byte, for a recorded history holding EOS tokens and the vocabulary's end ids, a chunk
that starts after earlier positions, one token, and a whole planned chunk from a nonzero position.

#### Scenario: A chunk after earlier positions
- **WHEN** a chunk of 9 tokens starts at position 17, three positions before an EOS
- **THEN** each token's rows hash the ids before the chunk and stop at the EOS, as the host's do
