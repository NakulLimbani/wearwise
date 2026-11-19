# Personal-photo collection protocol and consent (research use only)

Project: WearWise, COMS W4995 Deep Learning for Computer Vision (Columbia). Researchers: Nakul Limbani, Malhar Mangtani.

## What we need from you
Photos of your own clothes on your own phone, taken by you (or a friend who agrees to be photographed too).
- Pick 8-10 garments (tops, trousers, skirts, dresses, jackets). Include at least two similar-looking ones (e.g. two black jackets).
- For each garment: 2-3 photos worn (different poses or places), 1 flat-lay (on a bed/floor/table), 1 on a hanger.
- Vary background and lighting a little. Whole garment visible. Portrait orientation. No other people in the frame. Adults only (18+).
- Name files: C##_G##_worn|flat|hanger_s#_###.jpg (C = you, G = the garment, s = session). We will assign your C## number.
- Optional: 5-10 photos with one or more faces in frame (for testing face blurring).
Total time: about 30-45 minutes.

## What we do with them
- Annotate outlines of garments on some photos; compute visual features; test whether the system recognises the same garment across photos; test face blurring.
- Photos are stored privately (restricted drive; never in Git, never in a public dataset).
- Only the two researchers have access. Your photos are never used to train the product and never shared outside the course team.
- Your photos may be split into adaptation/validation/test groups by contributor.

## Consent (tick each line, sign, date)
- [ ] I am 18 or older and taking part voluntarily. I can stop at any time.
- [ ] The photos show only me, my clothes, or people who have also agreed.
- [ ] I agree my photos are used for the academic evaluation described above.
- [ ] I may withdraw my photos before ____ (date, before reports are submitted) by messaging the researchers, and they will be deleted.
- [ ] Photos will be deleted by ____ (date) after grading, unless I agree to longer retention here: ______
- [ ] OPTIONAL: my photos may appear (faces blurred) as example figures in the report/presentation. (Default: no.)
- [ ] OPTIONAL: my photos may contain my face for the face-blurring test.
Face blurring reduces but does not guarantee anonymity.

Name: ____________  Signature: ____________  Date: ______  Contact: ____________

## Researcher records (private sheet, not in Git)
contributor_id, consent_date, optional-permissions, withdrawal date, split group (assigned before experiments), garment_id list.