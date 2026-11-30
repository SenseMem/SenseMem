# Best practices for multimodal memory

Move a key from a blue box to a red pouch across two calls. In a third call, ask SenseMem
where it was first seen and where it was last seen. Open the timed source behind each
placement. The walkthrough adapts the scenario-driven evidence review in the
[LightMem-Ego demo](https://github.com/zjunlp/LightMem-Ego).

## Move a key, then ask what changed

Start the [live audio/video demo](live-demo.md#run-locally) with the configured embedding
endpoint, multimodal generation endpoint, and speech-to-speech service. Use a fresh
`data_dir` for this walkthrough, and keep it across all three calls. Open **最佳实践** in the
demo for the prompts.

| Call | What to do | What to check |
| --- | --- | --- |
| First observation | Show the key and put it in the blue box. Keep the key and box in view during the placement. | In **经历**, find the observation and open its original image or clip. The placement should be visible, and **理解中** may appear while the source is being processed. |
| A change | Start a new call and move the key from the blue box to the red pouch. | Check that both placements have distinct source times and that each source shows its own placement. |
| Later recall | Point the camera away from both containers. Start a third call and slowly ask “我最开始把钥匙放哪儿了？最后一次又放在哪儿？” | Watch for **正在回忆** while you speak. Open **召回** and check that the blue box comes first and the red pouch comes last, with the supporting originals in the right time order. |

Ask “红袋底部印着什么编号？” after keeping the underside out of view. Check that the system
reports insufficient evidence for the number. If the two-placement question returns only one
source, ask about each call separately and verify the two sources before accepting the sequence.
The **记忆已送入通话** status confirms delivery to the speech session. Judge each answer by
what the cited source shows.

To try a reversible memory change, use **暂时遗忘** on an eligible record from your demo.
Inspect the operation in **历史**, and undo it there when offered. Compare the record's
recall eligibility before and after the operation.

## Watch a recording become events

Open the [Best practices notebook](../examples/best_practices.ipynb) from `examples/` so its
`media/` paths resolve. Use a Jupyter kernel with the
[repository environment](../CONTRIBUTING.md#setup), `ffmpeg` on `PATH`, and a configured
generation endpoint that accepts audio and video. Set `BASE_URL` and `MODEL` in the configuration
cell. Read `API_KEY` from the process environment to keep credentials out of the notebook file.

The notebook sends 14 prepared windows of the Sintel trailer while event processing and
retrieval are running. Watch the first searchable event appear, then inspect the table that maps
events to input windows. Select a matching time range and play the retrieved original video
with its audio. Run the same semantic query before the recording starts to see an empty result,
then test the exclusive end of an actual detected event. Event boundaries and the order of
processing and retrieval depend on the configured models and the run.
See the [included recordings](../examples/media/README.md) for source and license information.

## Match the question to the evidence

| Scenario | Example question | Evidence to capture and verify |
| --- | --- | --- |
| Find an object | “Where did I put the spare key during the morning workshop?” | Save a timed image, video, or explicit observation as an episode. Search the workshop interval and show the last supported placement with its time. |
| Recall a conversation | “Which deadline did we agree on in the handoff?” | Save completed speech and its transcript with the same source provenance. Play the matching audio to verify exact wording or a disputed date. |
| Recap a time period | “What happened during the afternoon setup?” | Use explicit occurrence bounds, collect relevant episodes, and present them in source-time order. A bounded search supports a recap of the retrieved events. |
| Recall a routine | “What do I usually check before rehearsal?” | Look for recurring observations from independent occasions. Link the evidence behind a derived claim, or store a user-confirmed checklist as procedural memory. |
| Understand the current scene | “What is on the workbench right now?” | Supply a fresh camera observation through the live demo. Expire the current observation when its source becomes stale and label any historical recall with its original time. |
| Handle a change | “Where did I move the spare key after lunch?” | Capture the new placement with its own time. Search with `occurred_from`/`occurred_until` or inspect the timeline chronologically with `browse_timeline()` and `zoom_in()`. |

## Verify cross-session recall

Install `sensemem[local]` as in the [quick start](quickstart.md#1-install-sensemem). The first
run downloads the pinned embedding model. The example loads its text encoder and uses two
sequential owners of a temporary directory with two fictional placements at distinct times.

```python
from datetime import datetime, timedelta, timezone
from tempfile import TemporaryDirectory

from sensemem import Memory, MemoryCategory

morning = datetime(2026, 8, 20, 9, tzinfo=timezone.utc)
morning_end = morning + timedelta(minutes=5)
afternoon = morning + timedelta(hours=5)
query = "Where did Maya put the spare key?"
episode = MemoryCategory.EPISODIC

with TemporaryDirectory() as data_dir:
    config = {
        "data_dir": data_dir,
        "embedding": {
            "provider": "sentence-transformers",
            "model": "google/embeddinggemma-2",
            "revision": "f9972ac22e696a105c482202646979e33e4b5a1e",
            "modalities": ["text"],
        },
    }
    with Memory.from_config(config) as memory:
        captured = memory.capture(
            "Maya put the spare key in the blue toolbox.",
            memory_type=episode,
            occurred_at=morning,
            occurred_end=morning_end,
        )

    with Memory.from_config(config) as memory:
        assert memory.get(captured.id).content == captured.content
        assert not memory.search(query, memory_type=episode).hits
        memory.settle(memory_ids=[captured.id])
        moved = memory.add(
            "Maya moved the spare key to the cabinet.",
            memory_type=episode,
            occurred_at=afternoon,
        )
        for start, end, expected in (
            (morning, morning_end, captured),
            (afternoon, afternoon + timedelta(minutes=5), moved),
        ):
            hits = memory.search(
                query, memory_type=episode, occurred_from=start, occurred_until=end
            ).hits
            assert [hit.id for hit in hits] == [expected.id]
            print(hits[0].content)

        gap = memory.search(
            query, memory_type=episode, occurred_from=morning_end, occurred_until=afternoon
        )
        assert not gap.hits
```

The same question retrieves the blue toolbox in the morning and the cabinet in the afternoon.
The gap query excludes the morning event ending at its lower bound and the afternoon event
starting at its upper bound.
See [occurrence filters](memory-types-time-and-decay.md#event-time-and-strict-filters) for
the overlap rules. To keep memory across separate launches, use a persistent `data_dir` with
one live owner and compatible embedding settings.

## Connect capture, recall, and review

1. **Preserve source time and finality.** Record timezone-aware occurrence times and keep
   originals attached. Use `add()` for completed observations that must be searchable on
   return. Use `capture()` and host-scheduled `settle()` when durable acceptance comes first.
   For continuous audio/video, use a checkpointed `AsyncEventStream` and keep media acceptance
   independent of event processing. A final processing pass can leave an unfinished event
   pending. See [automatic event segmentation](omni-streaming-and-interaction-memory.md#automatic-event-segmentation).
2. **Choose the output your application needs.** Use `search()` or `search_events()` to inspect
   ranked hits or apply strict occurrence bounds, `browse_timeline()` and `zoom_in()` for
   progressive inspection of original clips, `operate()` for deterministic witnessed checks, and
   `ask()` for grounded answers with a configured generation backend. Handle empty search results
   and honor `AnswerResult.abstained`. See the [Python memory operations](api/python-memory.md).
3. **Make evidence reviewable.** Show record IDs and source times beside claims. Use
   `read_asset()` with the hit's record ID and asset ID to replay the original. Label
   transcripts and event synopses as derived. Inspect the original segment for claims about
   specific words, sounds, objects, or counts. If an event spans multiple storage parts, use
   its shared event ID and part order to reconstruct the full sequence.
4. **Test what the application can support.** Ask a question with known evidence, a similar
   question outside the event interval, and a question whose answer is absent from the
   recording. Reopen the same directory and check that the supported observation still
   resolves to its original evidence. For model-backed answers, compare the claim with the
   cited source and verify that strict answering abstains when evidence is insufficient.
   Record the model revision, fixture, and outcome when comparing configurations. See the
   [model quality gate](model-quality.md).
