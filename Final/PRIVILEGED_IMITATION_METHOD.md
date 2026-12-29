# Privileged teacher and image-only student

One shared teacher and one shared student across Circle, Austria, Barcelona,
Berlin and Torino. Montreal and Plechaty remain outside training. Starts are fixed
grid positions; training action noise varies 1x/2x/3x. Render mode remains
rgb_array_birds_eye. Collision stops local evaluation on all maps; this does not
reproduce official Austria recovery scoring.

## Teacher

The environment's complete drivable-area, progress and clearance maps are available
only to the teacher. A geometric preprocessing step selects the maximum-clearance
location in each of 1,000 progress bins and interpolates missing bins. This is a
route representation, not a controller or stored action sequence.

The policy receives 40 numbers: five forward route points at .5/1/2/3/5 metres in
vehicle coordinates, 24 forward virtual range measurements up to 6 metres, body
velocity and yaw rate, clearance, and previous motor/steering. Absolute position,
track name and whole-map image are not direct policy inputs. Simulator position
and orientation are used to derive the privileged local features.

PPO learns continuous [-1,1] motor/steering. MLP policy/value networks have two
128-unit hidden layers; lr=3e-4, n_steps=256 for each of five subprocess environments,
batch=256, epochs=5, gamma=.995, GAE=.95, clip=.15, target KL=.02, entropy=.005.
The small teacher MLP runs on CPU; the five physics worlds are isolated in separate
processes. Rewards and 0.08-second action intervals come from ProgressRace.

Every 25,000 total decisions, run fixed-start evaluations on all five tracks using
seeds9100/9101 and noise1x/3x. Save progress-ranked teacher checkpoints. The student
stage begins only if all ten episodes complete at least one lap without collision.
This is a conservative gate on a small reused validation set, not proof of unseen
map robustness. If no teacher passes, the run ends with a teacher and no deployable
student; the code does not imitate a failed teacher automatically.

## Student

StudentNet receives ONLY four 84x84 grayscale frames, divided by 255. CNN layers
are 32 channels/kernel8/stride4, 64/kernel4/stride2, 64/kernel3/stride1, followed by
3136->256->128->2 and tanh controls. No map, position, velocity or privileged
teacher features are provided to this network.

Start with up to 10,000 teacher demonstrations; train with SmoothL1 loss, Adam1e-4,
batch128, 1,000 updates per iteration. Then aggregate 2,500 new samples per DAgger
iteration: the teacher labels states visited by a mixture of teacher/student
controls. Teacher-control probability goes 1.0, .8, .6, .4, .2, 0 and remains zero.
The teacher continues providing labels when the student drives. A bounded 30,000
image/action buffer uses balanced map sampling. This is a bounded-memory DAgger
variant rather than an exact unlimited dataset aggregation implementation.

Validate the image student with seeds9200/9201, noise1x/3x. Save best and latest
student states separately. Teacher and student share one 24-hour wall-clock budget,
including evaluation. No student RL fine-tuning is automatically applied in this
first experiment. Teacher knowledge of invisible future geometry can still limit
how accurately an image-only student can imitate it; no score improvement is promised.

## Deployment

`vision_student.py --model PATH/student_best.pt --code CODE` loads only image-policy
weights, warms up, then uses the official client connection. It stacks gray frames
with INTER_AREA resizing, updating every four official .02-second steps. The
teacher, simulator state and map files are not used by the deployment agent.
Do not deploy teacher_best.zip; it requires privileged features unavailable in demo.

`privileged_imitation.py` implements training, gating, collection and evaluation.
Teacher TensorBoard/CSV are in teacher_logs; student losses/evaluations are JSON;
student_dataset.npz retains training images, teacher labels and sampling labels.
The project report and current demo model are separate and unchanged.

References: Learning by Cheating (Chen et al., CoRL 2020),
https://proceedings.mlr.press/v100/chen20a.html ; DAgger (Ross et al., 2011),
https://arxiv.org/abs/1011.0686 . This implementation is inspired by these workflows,
not a reproduction of their architectures or benchmark results.
