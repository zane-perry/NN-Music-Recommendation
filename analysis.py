import csv
import json
from difflib import get_close_matches

# Full song list
songs = [
    "Last Night - Morgan Wallen",
    "Cruise - Florida Georgia Line",
    "It’s Five o’clock Somewhere - Jimmy Buffet, Alan Jackson",
    "Jolene - Dolly Parton",
    "Texas Hold ‘Em - Beyonce",
    "Love Story - Taylor Swift",
    "Before He Cheats - Carrie Underwood",
    "Old Town Road - Lil Nas X",
    "Rap God - Eminem",
    "Sticky - Tyler, The Creator",
    "Gold Digger - Kanye West",
    "Big Dawgs - Hanumankind",
    "Trap Queen - Fetty Wap",
    "Alright - Kendrick Lamar",
    "Espresso - Sabrina Carpenter",
    "Blank Space - Taylor Swift",
    "The One that Got Away - Katy Perry",
    "What Makes You Beautiful - One Direction",
    "Bad Romance - Lady Gaga",
    "Hot To Go - Chappell Roan",
    "Thriller - Michael Jackson",
    "Happier Than Ever - Billie Eillish",
    "The Nights - Avicci",
    "Closer - The Chainsmokers",
    "Clarity - Zedd",
    "This is What You Came For - Calvin Harris",
    "Animals - Martin Garrix",
    "Griztronics - Subtronics, Griz",
    "Laserbeam - Ray Volpe",
    "365 -  Charli XCX",
    "Last Nite - The Strokes",
    "Riptide - Vance Joy",
    "My Type - Saint Motel",
    "Renegades - X Ambassadors",
    "Young Blood - The Naked & Famous",
    "Electric Feel - MGMT",
    "Heat Waves - Glass Animals",
    "Stressed Out - 21 Pilots",
    "I love Rock n Roll - Joan Jett",
    "You Give love a bad Name - Bon Jovi",
    "Supermassive Blackhole - Muse",
    "Come Together - The Beatles",
    "Seven Nation Army - White Stripes",
    "Under Pressure - Queen",
    "Woman - Doja Cat",
    "Anxiety - Doechii",
    "All the Stars - SZA",
    "Empire State of Mind - JAY Z",
    "Circles - Post Malone",
    "Hotline Bling - Drake"
]

# Sort the songs alphabetically
sorted_songs = sorted(songs)

# Normalize for matching (lowercase, no spaces, no punctuation)
def normalize(text):
    return ''.join(c.lower() for c in text if c.isalnum())

# Try to match favorite entry to official song list
def find_best_match(fav, candidates):
    norm_fav = normalize(fav)
    norm_candidates = {normalize(song): song for song in candidates}
    matches = get_close_matches(norm_fav, norm_candidates.keys(), n=1, cutoff=0.6)
    if matches:
        return norm_candidates[matches[0]]
    
    # Try looser match: just title (drop artist)
    for song in candidates:
        title_only = song.split('-')[0].strip()
        if normalize(title_only) == norm_fav:
            return song
    
    return None

# Generate one-hot vector for yes/no answers
def get_yes_no_vector(row, start_idx):
    yes_no_answers = row[start_idx:start_idx+50]
    mapping = {}
    for song, answer in zip(songs, yes_no_answers):
        mapping[song] = 1 if answer.strip().lower() == "yes" else 0
    return [mapping[song] for song in sorted_songs]

# Generate favorites one-hot vector
def get_favorites_vector(row, favorites_start_idx):
    favorites = [row[favorites_start_idx].strip(), row[favorites_start_idx+1].strip(), row[favorites_start_idx+2].strip()]
    mapping = {song: 0 for song in songs}
    for fav in favorites:
        if fav:
            matched = find_best_match(fav, songs)
            if matched:
                mapping[matched] = 1
            else:
                print(f"Warning: favorite '{fav}' not matched!")
    return [mapping[song] for song in sorted_songs]

# Main function
def csv_to_json(csv_filename, json_filename):
    data = []
    with open(csv_filename, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if not any(row):
                continue

            song_title_idx = 19  # adjust if necessary
            yes_no_start_idx = song_title_idx + 1
            favorites_start_idx = yes_no_start_idx + 50

            entry = {
                "input": row[song_title_idx].strip(),
                "output": get_yes_no_vector(row, yes_no_start_idx),
                "favorites": get_favorites_vector(row, favorites_start_idx)
            }
            data.append(entry)

    # Now write all at once as a proper JSON array
    with open(json_filename, 'w', encoding='utf-8') as jsonfile:
        json.dump(data, jsonfile, indent=2, separators=(',', ':'))

    # Print vector encoding info
    print("\nVector Encoding Song Order (Alphabetized):")
    for idx, song in enumerate(sorted_songs):
        print(f"{idx}: {song}")


# Example usage
csv_to_json('responses.csv', 'output.json')
