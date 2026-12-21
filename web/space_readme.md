---
title: Mobile RFP Classifier
emoji: 📱
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
short_description: Find SAM.gov notices that buy phones, tablets or wearables
---

# Mobile RFP Classifier

Finds US government contract notices on SAM.gov that buy smartphones, tablets or wearables. A fine-tuned
DistilBERT model runs in the visitor's browser with Transformers.js, so pasted or uploaded notices are
never sent to a server. A scheduled job updates this week's list every morning.

It makes mistakes: on 353 hand-labeled notices it found 68% of the real opportunities, and 74% of the
notices it flagged were real.

Uses public SAM.gov data only. An independent personal project, not affiliated with or endorsed by any
company or government agency.
