# LAFR Environments

| Environment               | Description                               | Observations                                                 |
|---------------------------|-------------------------------------------|--------------------------------------------------------------|
| Env                       | Base class                                | -                                                            |  
| SimpleDroneRacingEnv      | Drone racing with simple quadrotor model  | v, R, delta to next two gates' corners                       |
| DroneRacingEnv            | Drone racing with full model              | v, R, delta to next two gates' corners                       |
| SmoothDroneRacingEnv      | Smoothed out collision penalties          | v, R, delta to next two gates' corners                       |
| FunnelDroneRacingEnv      | Funnel penalty for diffsim training       | v, R, delta to next two gates' corners                       |
| CornerDroneRacingEnv      | Drone racing from corners                 | pixel coordinates of corners with validity flag, last action |
| EdgeDroneRacingEnv        | Drone racing from edge images             | Edge image (84x84), last action                              |
| SimpleHoveringEnv         | Hovering with simple quadrotor model      | p, R, v                                                      |
| HoveringStateEnv          | Hovering with full quadrotor model        | p, R, v                                                      |
| HoveringFeaturesEnv       | Hovering from visual feature observations | history of feature observations and last actions             |
| CircleTrackingStateEnv    | Circle tracking with full state obs       | p, R, v                                                      |
