# SPDX-License-Identifier: MIT
"""Observe a live ModelOS guest and evaluate reversible Unit changes."""
import argparse
import importlib
import json
import math
from pathlib import Path
import signal
import time

from eval.measure import better, observe, propose
from eval.transactions import Transactions
from eval.units import Runtime, units, _request


def registry(url, instance, plugins, manifest=None):
    result = units(url, instance, manifest)
    for name in plugins:
        additions = importlib.import_module(name).units(url, instance)
        if result.keys() & additions.keys():
            raise ValueError('duplicate Unit registration')
        result.update(additions)
    return result


def bind(adapters, compiled):
    """A host cannot add hot actions to a compiled-in guest implementation."""
    actions = set()
    for name, entry in compiled.items():
        if not set(entry['dependencies']) <= compiled.keys():
            raise ValueError(f'incomplete guest Unit: {name}')
        actions.update((adapter, op) for adapter, op in entry['actions'])
    for name, unit in adapters.items():
        if isinstance(unit, Runtime):
            unit.actions = tuple(op for op in unit.actions if (name, op) in actions)


def cycle(tx, instance, sample, choose, min_gain):
    before = sample()
    if not any(row[0] == instance for row in before['models']):
        raise ValueError('absent trial Instance')
    plan = choose(before)
    result = dict(before=before, changes=plan)

    def evaluate():
        result['after'] = sample()
        return better(before, result['after'], min_gain)

    result['kept'] = tx.run(plan, evaluate)
    return result


def unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f'duplicate key {name}')
        result[name] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('list', 'run', 'recover', 'rollback', 'rollback-all'))
    parser.add_argument('--url', required=True)
    parser.add_argument('--instance', type=int, required=True)
    parser.add_argument('--plugin', action='append', default=[], help='trusted Python module exporting units(url, instance)')
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--session', help='unique boot identifier, unchanged across controller restarts')
    parser.add_argument('--plan', type=Path, help='JSON array of trials, each a list of [unit, action, payload]')
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--min-gain', type=float, default=.05)
    parser.add_argument('--cycles', type=int, help='default one pass, 0 repeats until stopped')
    parser.add_argument('--settle', type=float, default=1)
    args = parser.parse_args()
    if (not all(math.isfinite(x) and x >= 0 for x in (args.min_gain, args.seconds, args.settle))
            or not args.seconds or (args.cycles is not None and args.cycles < 0)):
        parser.error('invalid observation settings')
    url = args.url.rstrip('/')
    stats = _request(url + '/modelos/control/stats')
    compiled = stats.get('units', {})
    adapters = registry(url, args.instance, args.plugin, stats.get('adapters'))
    if args.command == 'list':
        snapshot = adapters['tuning'].snapshot()
        bind(adapters, compiled)
        available = {}
        for name, unit in adapters.items():
            if hasattr(unit, 'description'):
                available[name] = unit.description(snapshot)
            else:
                available[name] = dict(requires=unit.requires, actions=unit.actions)
        print(json.dumps(dict(compiled=compiled, units=available, parameters=snapshot['parameters'])))
        return
    if not args.session or not args.journal:
        parser.error('provide --journal and --session for all changes and recovery')
    plans = None
    if args.plan:
        plans = json.loads(args.plan.read_text(), object_pairs_hook=unique)
        if not isinstance(plans, list) or not plans:
            parser.error('empty or invalid trial list')
    target = [url, args.instance, args.session, args.plugin]
    with Transactions(args.journal, target, adapters) as tx:
        if args.command == 'rollback':
            tx.rollback()
        elif args.command == 'rollback-all':
            tx.rollback_all()
        if args.command != 'run':
            print(json.dumps(dict(command=args.command, retained=bool(tx.data['retained']))))
            return

        bind(adapters, compiled)
        if not plans and 'patch' not in adapters['tuning'].description()['actions']:
            parser.error('running image does not support guarded tuning')

        def stop(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)

        class InvalidWindow(Exception):
            pass

        def sample():
            time.sleep(args.settle)
            try:
                return observe(url, args.seconds)
            except ValueError as error:
                raise InvalidWindow(str(error)) from error

        def choose(before):
            if plans:
                return plans[index % len(plans)]
            patch = propose(adapters['tuning'].parameters(), before, index)
            return [('tuning', 'patch', patch)]

        count = args.cycles if args.cycles is not None else len(plans or [None])
        index = 0
        while not count or index < count:
            try:
                result = cycle(tx, args.instance, sample, choose, args.min_gain)
            except InvalidWindow as error:
                if tx.data['pending']:
                    raise
                result = dict(kept=False, skipped=str(error))
            print(json.dumps(dict(index=index, **result), allow_nan=False), flush=True)
            index += 1


if __name__ == '__main__':
    main()
