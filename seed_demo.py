"""
seed_demo.py - add or remove the sample (demo) profiles.

    python seed_demo.py --remove     remove all demo suppliers and demo accounts (start with an empty platform)
    python seed_demo.py --add        (re)install the demo suppliers; existing ones are never duplicated

Real registrations are never touched.
"""
import sys

import database as db

if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    db.init_db()
    conn = db.connect()
    if action == "--remove":
        print(f"Removed {db.remove_demo_data(conn)} demo suppliers.")
    elif action == "--add":
        print(f"Added {db.add_demo_data(conn)} demo suppliers.")
    else:
        print(__doc__)
    conn.close()
