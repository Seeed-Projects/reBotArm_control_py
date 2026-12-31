# Hopcan static identification

Unmodified RS subset of [hopcan/Parameter-Identification, static stage](https://github.com/hopcan/Parameter-Identification/tree/b7fda9b10dbfb496b41e1b132d32cc1034b23375/Static-Parameter-Identification) at `b7fda9b10dbfb496b41e1b132d32cc1034b23375`. See the [Hopcan MIT license](LICENSE) and the [Seeed model source](https://github.com/Seeed-Projects/reBot-DevArm/tree/a5dc7d8b2c822d90ede0bb0dd4796822a998216d/Rebot_Arm_description/RS).

Example 13 runs the original collection and fitting entry points as separate processes. It snapshots the [100-pose plan](results/hardware_rs/rs_hw_static_plan.csv) into each session and inherits Hopcan’s default count and speed settings. The SDK supplies the RS configuration, Python helpers and fixed-gripper URDF. This subset omits meshes, DM assets and measured datasets. Use the example wrapper for session checks and output handling. Running the upstream collector directly can immediately enable the motors and move the arm.

The SDK keeps this directory separate from the external dynamic checkout. The upstream fitter copies output into a sibling `Dynamic-Parameter-Identification` directory if present. Example 13 passes the fitted NPZ from its own session explicitly, so the user's data stays local and the external checkout stays clean.
