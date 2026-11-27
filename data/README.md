# Data

Small, versioned datasets only:

- annotated traces produced by the fault-injection campaign, in shapes
  compatible with the TRAIL and MAST datasets so that they can be compared and
  reused;
- hand-labelled calibration subsets for the judge, with the labelling
  guidelines that produced them.

Raw span streams and model-call caches are not versioned; they are written to
`artifacts/` and archived with each tagged snapshot.
