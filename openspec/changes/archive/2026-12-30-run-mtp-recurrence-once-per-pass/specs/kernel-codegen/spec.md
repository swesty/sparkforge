# Spec Delta

## MODIFIED Requirements

### Requirement: The accepted row's state is selected on the device

Codegen SHALL generate a kernel that copies the conv and PLE histories of the row the accept kernel chose to where the
next round reads them, and the number of verify rows kept to the count the next round's GDN recurrence applies, with the
row index read from device memory, so a captured graph resumes from it.

#### Scenario: One draft accepted
- **WHEN** the accept kernel records that one draft was accepted
- **THEN** the select kernel copies the histories written after verify row 1 to the next round's input and sets the count to 2
