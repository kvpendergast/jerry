uint8 RECOGNIZED=0
uint8 UNKNOWN=1
uint8 LEFT=2

std_msgs/Header header
uint8 type
string track_id
string person_id        # empty for UNKNOWN
string name             # empty for UNKNOWN
float32 confidence
float64 pan
float64 tilt
