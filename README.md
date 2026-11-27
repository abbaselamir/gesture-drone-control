# Gesture Drone Control

## Gesture controls

- Hold `like` to take off.
- Hold `stop` to land.
- Hold `ok` to move forward or `peace` to move backward.
- While flying with `like`, `ok`, or `peace`, move your hand left/right to steer and up/down to climb/descend.
- `nogesture` pauses movement commands and makes the drone hover.

Takeoff and landing gestures must be detected for about 10 frames. Directional gestures must be stable for 3 frames. If the hand is lost, the controller returns to hover; if the hand-control process stops sending commands, the drone begins landing.