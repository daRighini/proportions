// Pixels in, raw keypoints out: detect people, then run both pose models on each.

import { POSE_SIZE } from "./models.js";
import { cropInput, decodeKeypoints, detBoxes, detInput, selectPersons } from "./vision.js";

export async function estimatePoses(image, models, detection) {
  const { tensor, ratio } = detInput(image);
  const [dets] = await models.detect(tensor);
  const persons = selectPersons(detBoxes(dets.data, ratio, image.width, image.height), detection.score_threshold, detection.max_persons);
  const poses = [];
  for (const { box, score } of persons) {
    // Both pose models take the same crop.
    const crop = cropInput(image, box, ...POSE_SIZE);
    const wb = decodeKeypoints(await models.wholebody(crop.tensor), crop.center, crop.scale, ...POSE_SIZE);
    const body = decodeKeypoints(await models.body(crop.tensor), crop.center, crop.scale, ...POSE_SIZE);
    poses.push({ bbox: box, det_score: score, wb_xy: wb.xy, wb_score: wb.score, wb_z: wb.z, h26_xy: body.xy, h26_score: body.score });
  }
  return poses;
}
