# Five failures on the split B test set

Green boxes are labels, red boxes are detections (score 0.25 or higher).
The causes are judged from the images and have not been tested.
Images are from MODD2 (University of Ljubljana).

## 1. Missed: object cut off at the edge, and a distant boat
![cut off at edge](1_cut_off_at_edge.jpg)

Both labels are missed. Only part of the inflatable is inside the frame, and the
motorboat is small against the far shore.
**Next:** train with more partly visible objects; try a larger input size.

## 2. Missed: white dinghy against a pale wall
![boat against wall](2_boat_against_wall.jpg)

The dinghy has little contrast with the breakwater, and the far boat is only a few
pixels wide.
**Next:** add more harbour-wall frames; try a larger input size or tiles.

## 3. Double box on one dinghy, motorboat missed
![double box](3_double_box.jpg)

Two boxes of different height cover the same dinghy and person, probably because it
is unclear where the object starts. The distant motorboat is missed.
**Next:** tune the duplicate-removal overlap on validation data, checking that
separate boats are not merged.

## 4. False alarm: dark end of a quay
![false alarm on quay](4_false_alarm_on_quay.jpg)

A low dark shape against bright water looks like a small boat.
**Next:** add more shoreline frames without obstacles to training.

## 5. False alarms: quay wall seen close up
![false alarm on wall](5_false_alarm_on_wall.jpg)

Three large boxes cover the wall and sky. Views this close to a wall are likely rare
in the training recordings.
**Next:** add such frames as negatives; reject boxes that lie fully above the water.
