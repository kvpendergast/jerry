string track_id      # "t3"
string person_id     # UUID from people.db, empty if unknown
string name          # empty if unknown
# name may be provisional while state is TENTATIVE
string state         # KNOWN, UNKNOWN, AWAITING_NAME, TENTATIVE
float32 score        # best match score
int32 x              # bounding box, pixels
int32 y
int32 width
int32 height
