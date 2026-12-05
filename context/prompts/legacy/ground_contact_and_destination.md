# Ground contact and placement landmarks

Use the latest snapshot with two calibrated RGB views when the next manipulation depends on an unmeasured contact point or destination. A move, grasp or release receipt that contains both camera images and calibration is already a usable snapshot.

- Before the first contact, identify the requested object by a visible distinguishing feature. Pick one physical landmark you can see in both views, such as the same end of a handle or the same printed corner. Use locate with both original-image [row, column] pixels. Inspect the two returned markers for identity and read the valid world point when planning the approach.
- After a short test lift, measure a visible landmark on the destination before the first transfer or placement that needs its position. Relate the measured point to the desired release pose. For an articulated target, check the moving part after contact. Reuse a measurement while the object and destination are stationary.
- If the rays disagree, inspect which marker missed the landmark. Keep the better marker and correct the other once on the same snapshot. If the landmark is hidden or ambiguous, obtain a different wrist view and choose a shared visible feature. When the motion is a known relative lift or retreat, proceed using the measured pose.
