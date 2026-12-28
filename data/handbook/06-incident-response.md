# Incident Response

## Severity levels
SEV1 means a full outage or a confirmed leak of customer data. SEV2 means a major feature is broken for many customers, with no workaround. SEV3 means a limited problem or one that has a workaround. If you are unsure, choose the higher level. Lowering it later costs nothing.

## Response times
The on-call engineer must acknowledge a SEV1 page within 5 minutes and a SEV2 page within 15 minutes. SEV3 incidents are handled on the next working day. A page that nobody acknowledges goes to the secondary on-call engineer after 10 minutes, and then to the engineering manager.

## Roles
The first responder is the incident commander until they hand the role over. The commander coordinates and does not debug. For a SEV1, a communications lead from customer support joins within 30 minutes.

## Communication
Open a dedicated incident channel for every SEV1 and SEV2. Update the public status page within 20 minutes of declaring a SEV1. After that, post an update every 30 minutes for a SEV1 and every two hours for a SEV2, even if nothing has changed. Only the communications lead speaks to customers, and only the press office speaks to journalists.

## Data breaches
If personal data may have been exposed, tell the data protection officer immediately, day or night. The law may require us to notify the regulator within 72 hours of becoming aware of the breach. Do not delete logs or restart affected machines, because they are evidence.

## After the incident
Hold a blameless review within five working days of a SEV1 or SEV2. The incident commander writes the report. Follow-up actions from a SEV1 must be finished within 30 days, and the engineering director tracks them.

## On-call rota
On-call shifts last one week and change over on Mondays at 10:00. Engineers are paid $350 for each on-call week, plus time off for any work between 22:00 and 07:00. Nobody should be on call more than one week in four.
