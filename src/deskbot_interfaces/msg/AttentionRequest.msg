string kind       # "none", "person", "largest_face", "object", "point", "unknown"
string id         # person: name, person_id, or track id; object: label/detector event name; unknown: comma-separated track ids to pass over (empty passes over nobody)
float32 x         # for "point": normalized image coords, -1..1
float32 y
string source     # who asked, e.g. "brain", "test" (stored and logged only for now)
uint8 priority    # reserved; stored and logged, not used yet
