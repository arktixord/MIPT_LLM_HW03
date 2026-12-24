#!/usr/bin/env python3
"""Basic CPU self-tests for HW3 pure-Python logic (no torch/transformers needed)."""
import json
import unittest

from common import (
    build_messages, build_no_tool_rows, gold_answer_text, json_array_closed, parse_calls,
    select_few_shot,
)


def row(i=0, answers=None):
    return {
        "id": f"x_{i}",
        "query": "What is the weather in Paris?",
        "tools": [{"name": "get_weather", "parameters": {"city": {"type": "str"}}}],
        "answers": answers if answers is not None else
        [{"name": "get_weather", "arguments": {"city": "Paris"}}],
    }


class TestCommon(unittest.TestCase):
    def test_parse_plain(self):
        text = '[{"name": "get_weather", "arguments": {"city": "Paris"}}]'
        self.assertEqual(parse_calls(text), [{"name": "get_weather", "arguments": {"city": "Paris"}}])

    def test_parse_empty_and_extra(self):
        self.assertEqual(parse_calls("[]"), [])
        self.assertEqual(parse_calls("```json\n[]\n```"), [])
        # only a genuine top-level JSON value is accepted; prose around is rejected
        self.assertIsNone(parse_calls("Sure:\n```json\n[]\n```"))
        self.assertIsNone(parse_calls("Answer: [] done"))

    def test_parse_single_object_and_args_string(self):
        self.assertEqual(
            parse_calls('{"name": "f", "arguments": "{\\"x\\": 1}"}'),
            [{"name": "f", "arguments": {"x": 1}}],
        )

    def test_parse_invalid(self):
        self.assertIsNone(parse_calls("not json"))
        self.assertIsNone(parse_calls('[{"arguments": {}}]'))
        self.assertIsNone(parse_calls('[{"name": "f", "arguments": [1]}]'))
        # malformed outer JSON must not yield a nested call
        self.assertIsNone(parse_calls('[{"name": "f", "arguments": {}}'))
        self.assertIsNone(parse_calls('[{"name": "f", "arguments": {}}] trailing'))
        self.assertIsNone(parse_calls('prefix [{"name": "f", "arguments": {}}]'))

    def test_json_closed(self):
        self.assertFalse(json_array_closed('[{"name": "f"'))
        self.assertTrue(json_array_closed('[{"name": "f", "arguments": {"x": "]"}}]'))
        self.assertTrue(json_array_closed("```json\n[]\n```"))
        self.assertTrue(json_array_closed("```json[]"))
        self.assertTrue(json_array_closed("```json[{\"name\": \"f\", \"arguments\": {}}]"))
        self.assertFalse(json_array_closed("```json[{\"name\": \"f\""))
        # brackets in prose must not trigger the stop criterion
        self.assertFalse(json_array_closed("think []"))
        self.assertFalse(json_array_closed("Here is the answer [not json]"))
        self.assertFalse(json_array_closed("Note [1] then {"))

    def test_messages_and_few_shot(self):
        train = [row(i, answers=[{"name": "f", "arguments": {"a": k}}] * k) for i, k in
                 enumerate([1, 2, 3, 1])]
        shots = select_few_shot(train, 3)
        self.assertEqual(len(shots), 3)
        msgs = build_messages(row(), shots)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(len(msgs), 1 + 2 * 3 + 1)
        self.assertEqual(msgs[-2]["role"], "assistant")
        self.assertEqual(msgs[-1]["role"], "user")
        self.assertEqual(gold_answer_text(row()), '[{"name":"get_weather","arguments":{"city":"Paris"}}]')

    def test_no_tool_synthesis(self):
        rows = [
            {"id": "a", "query": "q1", "tools": [{"name": "f"}, {"name": "g"}],
             "answers": [{"name": "f", "arguments": {}}]},
            {"id": "b", "query": "q2", "tools": [{"name": "f"}],
             "answers": [{"name": "f", "arguments": {}}]},
        ]
        synth = build_no_tool_rows(rows, 1, seed=7)
        self.assertEqual(len(synth), 1)
        self.assertEqual(synth[0]["answers"], [])
        self.assertEqual([t["name"] for t in synth[0]["tools"]], ["g"])
        self.assertEqual(synth, build_no_tool_rows(rows, 1, seed=7))

    def test_official_score_compat(self):
        import score
        ref = [row(0), row(1, answers=[])]
        pred = [
            {"id": "x_0", "calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]},
            {"id": "x_1", "calls": []},
        ]
        res = score.score(pred, ref)
        self.assertAlmostEqual(res["accuracy"], 1.0)
        pred[0]["calls"] = None
        self.assertAlmostEqual(score.score(pred, ref)["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
