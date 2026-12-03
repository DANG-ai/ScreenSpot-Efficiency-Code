"""SSEB operation tracking. No model reply is executed or repaired."""
import json, re
from time import perf_counter_ns

ACTUAL = frozenset(('mouse_move','left_click','right_click','double_click','middle_click',
                   'left_click_drag','scroll','key','type','triple_click','key_down','key_up'))

def track_operations(raw, result, behavior):
    tick = perf_counter_ns()
    records, durations = [], []
    for match in re.finditer(r'<tool_call>(.*?)</tool_call>', raw, re.DOTALL):
        item_tick = perf_counter_ns()
        try:
            call = json.loads(match.group(1))
            args = call.get('arguments', {}) if isinstance(call, dict) else {}
            action = args.get('action') if isinstance(args, dict) else None
            records.append(dict(call=call, action=action,
                actual=isinstance(call,dict) and call.get('name')=='computer_use' and action in ACTUAL))
        except (TypeError, ValueError) as exc:
            records.append(dict(error=str(exc),actual=False))
        finally:
            durations.append(perf_counter_ns()-item_tick)
    result['operation_audit'] = records
    result['operation_audit_json_ns'] = durations
    result['has_actual_action'] = any(r['actual'] for r in records)
    if result['has_actual_action']:
        # A first wait cannot hide operations later in the same reply.
        if result.get('no_action'):
            result.update(parse_ok=False, points_rel=[], original_points_px=[],
                          error='Mixed wait/termination and actual operation in one answer')
        result['no_action'] = False
    if behavior == 'swipe':
        names = [r.get('action') for r in records]
        result['action_sequence'] = names
        result['action_sequence_valid'] = names == ['mouse_move','left_click_drag']
    elapsed = perf_counter_ns()-tick
    result['operation_audit_ns'] = elapsed
    result['parsing_total_ns'] = result.get('parsing_total_ns',0)+elapsed
    return result
