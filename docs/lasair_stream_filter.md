# Saving the filter on Lasair, with its stream switched on

The stream pipeline (`stream/`) listens to a Lasair topic. A topic exists for
each filter saved on the Lasair web site with its stream switched on. The
filter below is the archive pipeline's Part A filter as shipped
(`sherlock_filter` in `config/pipeline.yaml`).

## Steps

1. Log in at `https://lasair.lsst.ac.uk`.
2. Go to **Filters**, then **Create New**.
3. Fill in the three boxes with the text below.
4. Press **Run Filter**: it should return rows and no error.
5. Press **Save**; give a short name with no spaces.
6. In the save dialog set the streaming choice to **kafka stream**.
7. The filter's page then shows its topic name, of the form
   `lasair_<your user number><filter name>`. Put that name in
   `stream/stream.yaml` under `trigger: topic:`.

## What to type

**SELECT**

```
objects.diaObjectId, objects.ra, objects.decl, objects.glat,
objects.nDiaSources, objects.firstDiaSourceMjdTai, objects.lastDiaSourceMjdTai,
objects.tns_name,
sherlock_classifications.classification,
sherlock_classifications.separationArcsec
```

**FROM (tables)**

```
objects, sherlock_classifications
```

**WHERE**

```
ABS(objects.glat) > 5.0
AND objects.nDiaSources >= 2
AND objects.tns_name IS NULL
AND (sherlock_classifications.classification IS NULL
     OR sherlock_classifications.classification NOT IN ('VS','CV','BS','AGN','VARIABLE'))
AND (sherlock_classifications.separationArcsec IS NULL
     OR sherlock_classifications.separationArcsec BETWEEN 0.5 AND 10.0)
AND objects.firstDiaSourceMjdTai > mjdnow() - 100
```

## Notes

- If Lasair does not accept the last line of the WHERE (`mjdnow()`), leave it
  out: the stream pipeline applies the 100-day cut itself on every message.
- With the ten columns of the SELECT in the message, Part A needs no request
  to Lasair. Without them each batch costs look-ups against Lasair's limit of
  100 calls an hour.
- The stream pipeline applies the current settings again on every message, so
  a looser filter at Lasair is harmless; a tighter one loses objects. If the
  numbers in `sherlock_filter` are changed, change the saved filter too.

## After saving

```bash
python stream/probe_streams.py lasair <part of the topic name>   # does it carry messages?
python stream/lsn_stream.py --topic <topic name> --follow        # listen
```
