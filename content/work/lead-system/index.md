---
title: "Lead system"
slug: lead-system
date: 2026-12-08
draft: true
# DRAFT, Evans to rewrite every section and pick the real title. No company or client names anywhere.
---

## The problem

DRAFT, Evans to rewrite.

- [Placeholder: Evans to write the problem.]

## What I built

DRAFT, Evans to rewrite.

- A DM bot, live Oct 9.
- A form, live Oct 20.
- A booking flow.
- The automations behind them.
- Stack: n8n, GoHighLevel, ManyChat, ClickUp, Quickbase, OpenAI API.

## Results

DRAFT, Evans to rewrite.

- Since Oct 14, for the whole lead system:
- More than 300 calls booked.
- Over 100 calls held.
- 54 deals won. The sales team closed the deals.
- Over $250k collected up front passed through the system.

## What broke and how I found it

DRAFT, Evans to rewrite.

- Nov 2: a form-to-project workflow never fired. Webhook health showed 3 failures; the trigger had been created without a webhook ID. Fixed in about 7 minutes, 3 forms re-run, all 50 webhook triggers audited.
- Oct 22: a UK phone number caused 8 failed submissions. Alerts at 6:02 a.m. ET, fix live at 6:56, lead recovered at 6:57. A bad phone number can no longer block a lead.
