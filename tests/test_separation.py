"""The test-time method (stack/) reads no simulator state and steps no physics. Run:  python tests/test_separation.py

Checked on the source text of every file under stack/:
    no environment class of the course is built, no privileged or recorded simulator state is read, no physics is stepped;
    the course's scene builder is called once, in agent.Robot, with the constant scene number 0 (to compile the robot's model).
"""
import re
from pathlib import Path

STACK = Path(__file__).resolve().parents[1] / 'stack'
FORBIDDEN = ('privileged(', 'env.history', 'object_pose', 'mj_step', 'mj_setState', 'VariedBoxEnv', 'StackTaskEnv', 'BoxStackEnv(', 'import assignment', 'from assignment')


def main():
    files = sorted(STACK.rglob('*.py'))
    assert files
    for path in files:
        text = path.read_text()
        for word in FORBIDDEN:
            assert word not in text, f'{path.relative_to(STACK.parent)} contains {word!r}'
        scenes = re.findall(r'varied_box_scene\(([^)]*)\)', text)
        assert scenes == (['0'] if path.name == 'agent.py' else []), f'{path.relative_to(STACK.parent)}: scene builder called with {scenes}'
    print(f'ok: {len(files)} files under stack/')


if __name__ == '__main__':
    main()
