# Labeling Guidelines (v1.3, 2026-12-19: clarified components and accessories)

These rules decide which label each SAM.gov notice gets. The LLM labeler, the
weak-labeling rules and the human gold-set review all follow **this one document**,
so labels stay consistent no matter who (or what) assigns them.

Each notice gets **exactly one** label. If more than one category applies, use the
priority order in the "Tie-breaking" section.

---

## Labels

### `SMARTPHONE`
The notice buys, leases or refreshes **mobile phones** as a main deliverable.
- Includes: smartphones, rugged / ruggedized phones, push-to-talk handsets with a
  smartphone OS, phone refresh / replacement programs, phone purchases bundled with
  accessories.
- Excludes: desk phones, VoIP handsets, satellite-only phones (→ `NOT_RELEVANT`, *decision D1*).

### `TABLET`
The notice buys or leases **tablets** as a main deliverable.
- Includes: consumer and rugged tablets, tablets for field inspection, classroom or
  clinical use, and detachable 2-in-1s *(decision D2)*.
- Excludes: laptops, desktops, e-readers.

### `WEARABLE`
The notice buys **body-worn smart devices**.
- Includes: smartwatches, fitness trackers, smart rings, wireless earbuds sold as a
  device purchase.
- Excludes: body-worn cameras for law enforcement *(decision D3)*, medical monitors
  that are FDA-regulated devices, hearing aids.

### `MOBILE_SERVICE_BUNDLE`
The notice is mainly a **wireless service** contract that **includes devices**.
- Includes: wireless voice/data plans with phones or tablets supplied, device-as-a-service,
  carrier contracts with device refresh.
- Excludes: service-only contracts with no devices *(decision D4)*.

### `NOT_RELEVANT`
Everything else. Most notices land here.

**Scope rule:** this project filters **device hardware only**. Notices that relate to
mobile devices but don't buy the devices are `NOT_RELEVANT`. That covers mobile device
management (MDM/EMM) software, mobile security, and repair or maintenance services.
Standalone accessories (cases, chargers, docks, mounts) also count here *(decision D8)*.
Accessories bought **together with** devices get the device's label.

**Main deliverable, not a minor part:** if a phone, tablet or wearable is only a small part of
a larger system, kit, vehicle, study or service, the notice is `NOT_RELEVANT`. Example: a laser
scanner kit that includes one tablet.

**Names can mislead:** an accessory sold alone is `NOT_RELEVANT` even if its name contains a
device word (a "tablet shield" is a case, *decision D8*). In pharmacy notices, "tablet" means
a pill: pill-counting machines are `NOT_RELEVANT`.

**Early-stage notices (RFI, sources sought, presolicitation, market research):** label them
by what the government **may buy**, exactly as if it were a solicitation. Never choose
`NOT_RELEVANT` just because a notice is "only an RFI" or "not a solicitation" *(decision D6)*.

**"End User Device" (EUD) notices:** "EUD" is a DoD term that covers mobile handsets,
tablets, laptops and desktops. Mentioning EUD does **not** make a notice relevant by
itself. Label it by the devices it actually buys:
- includes phones, tablets or wearables → the matching device label (use the tie-breaking order if several apply)
- laptops, desktops or unspecified "EUDs" only → `NOT_RELEVANT`
- EUD installation or support services with no device purchase → `NOT_RELEVANT`

---

## Tie-breaking (if more than one label fits)
Pick the first one that fits, in this order:
1. `MOBILE_SERVICE_BUNDLE` (if a service plan includes devices)
2. `SMARTPHONE`
3. `TABLET`
4. `WEARABLE`
5. `NOT_RELEVANT`

*(Decision D5)*

---

## Decisions log (decided 2026-12-17)

| ID | Question | Decision | Rationale |
|----|----------|----------|-----------|
| D1 | Satellite phones | NOT_RELEVANT | Separate product category and supply chain from smartphones |
| D2 | Detachable 2-in-1 laptops | TABLET | Tablet form factor; competes directly with tablets in device purchases |
| D3 | Law-enforcement body cameras | NOT_RELEVANT | Camera / evidence-system market, not smart wearables |
| D4 | Wireless service with no devices | NOT_RELEVANT | No device hardware is purchased |
| D5 | Tie-breaking order | as listed above | Gives one deterministic label for multi-category notices |
| D6 | Notice types | Include solicitations, pre-solicitations, sources sought, RFIs | Early-stage notices are early signals; recall is the priority |
| D7 | Award notices | Drop | The contract is already awarded and can't be bid on |
| D8 | Standalone accessories, no devices | NOT_RELEVANT | Project scope is device hardware only |
| — | `MOBILITY_OTHER` label | Removed | Project scope is device hardware only; the label was too fuzzy to apply consistently |
| — | `MOBILE_SERVICE_BUNDLE` label | Kept | Government device purchases often come through carrier contracts |
| D9 | "End User Device" (EUD) notices | Label by the devices actually bought | EUD also covers laptops/desktops; the term alone isn't enough |

---

## Clarifications from the human review (added 2026-12-23)

The human reviewer settled these two cases while labeling the gold set, and the gold labels follow
them. The LLMs labeled with the text above only. The labeling code leaves this section out of their
prompt, so every LLM gets the same instructions and none is given rules learned from the test notices.

| ID | Question | Decision | Rationale |
|----|----------|----------|-----------|
| D10 | Medical or test equipment built on a tablet, such as a tablet audiometer | NOT_RELEVANT | The buyer needs the instrument. A company that sells only tablets couldn't fill the order |
| D11 | Phone-shaped Android handhelds with a built-in barcode scanner, such as the Zebra TC22 | SMARTPHONE | It has a smartphone's form and operating system, with or without a cellular connection |

D11 does not cover plain barcode scanners, such as corded or cordless scan guns. Those are `NOT_RELEVANT`.
