import json

# 50 songs sorted alphabetically
songs_sorted = [
    "365 -  Charli XCX",
    "All the Stars - SZA",
    "Alright - Kendrick Lamar",
    "Animals - Martin Garrix",
    "Anxiety - Doechii",
    "Bad Romance - Lady Gaga",
    "Before He Cheats - Carrie Underwood",
    "Big Dawgs - Hanumankind",
    "Blank Space - Taylor Swift",
    "Circles - Post Malone",
    "Clarity - Zedd",
    "Closer - The Chainsmokers",
    "Come Together - The Beatles",
    "Cruise - Florida Georgia Line",
    "Electric Feel - MGMT",
    "Empire State of Mind - JAY Z",
    "Espresso - Sabrina Carpenter",
    "Gold Digger - Kanye West",
    "Griztronics - Subtronics, Griz",
    "Happier Than Ever - Billie Eillish",
    "Heat Waves - Glass Animals",
    "Hot To Go - Chappell Roan",
    "Hotline Bling - Drake",
    "I love Rock n Roll - Joan Jett",
    "It’s 5 o’clock Somewhere - Jimmy Buffet, Alan Jackson",
    "Jolene - Dolly Parton",
    "Laserbeam - Ray Volpe",
    "Last Night - Morgan Wallen",
    "Last Nite - The Strokes",
    "Love Story - Taylor Swift",
    "My Type - Saint Motel",
    "Old Town Road - Lil Nas X",
    "Rap God - Eminem",
    "Renegades - X Ambassadors",
    "Riptide - Vance Joy",
    "Seven Nation Army - White Stripes",
    "Sticky - Tyler, The Creator",
    "Stressed Out - 21 Pilots",
    "Supermassive Blackhole - Muse",
    "Texas Hold ‘Em - Beyonce",
    "The Nights - Avicci",
    "The One that Got Away - Katy Perry",
    "This is What You Came For - Calvin Harris",
    "Thriller - Michael Jackson",
    "Trap Queen - Fetty Wap",
    "Under Pressure - Queen",
    "What Makes You Beautiful - One Direction",
    "Woman - Doja Cat",
    "You Give love a bad Name - Bon Jovi",
    "Young Blood - The Naked & Famous"
]

# Clusters from your list
clusters = [
    [
        "Last Night - Morgan Wallen",
        "Cruise - Florida Georgia Line",
        "It’s 5 o’clock Somewhere - Jimmy Buffet, Alan Jackson",
        "Jolene - Dolly Parton"
    ],
    [
        "Texas Hold ‘Em - Beyonce",
        "Love Story - Taylor Swift",
        "Before He Cheats - Carrie Underwood",
        "Old Town Road - Lil Nas X"
    ],
    [
        "Rap God - Eminem",
        "Sticky - Tyler, The Creator",
        "Gold Digger - Kanye West",
        "Big Dawgs - Hanumankind",
        "Trap Queen - Fetty Wap",
        "Alright - Kendrick Lamar"
    ],
    [
        "Espresso - Sabrina Carpenter",
        "Blank Space - Taylor Swift",
        "The One that Got Away - Katy Perry",
        "What Makes You Beautiful - One Direction",
        "Bad Romance - Lady Gaga",
        "Hot To Go - Chappell Roan",
        "Thriller - Michael Jackson",
        "Happier Than Ever - Billie Eillish"
    ],
    [
        "The Nights - Avicci",
        "Closer - The Chainsmokers",
        "Clarity - Zedd",
        "This is What You Came For - Calvin Harris"
    ],
    [
        "Animals - Martin Garrix",
        "Griztronics - Subtronics, Griz",
        "Laserbeam - Ray Volpe",
        "365 -  Charli XCX"
    ],
    [
        "Last Nite - The Strokes",
        "Riptide - Vance Joy",
        "My Type - Saint Motel",
        "Renegades - X Ambassadors"
    ],
    [
        "Young Blood - The Naked & Famous",
        "Electric Feel - MGMT",
        "Heat Waves - Glass Animals",
        "Stressed Out - 21 Pilots"
    ],
    [
        "I love Rock n Roll - Joan Jett",
        "You Give love a bad Name - Bon Jovi",
        "Supermassive Blackhole - Muse",
        "Come Together - The Beatles",
        "Seven Nation Army - White Stripes",
        "Under Pressure - Queen"
    ],
    [
        "Woman - Doja Cat",
        "Anxiety - Doechii",
        "All the Stars - SZA",
        "Empire State of Mind - JAY Z",
        "Circles - Post Malone",
        "Hotline Bling - Drake"
    ]
]

# Build song -> set of other songs in same cluster
song_to_cluster_set = {}
for cluster_songs in clusters:
    for song in cluster_songs:
        song_to_cluster_set[song] = set(cluster_songs)

# Now generate one-line JSON objects
with open('dummy_clustered_data.json', 'w', encoding='utf-8') as f:
    f.write('[\n')
    for idx, song in enumerate(songs_sorted):
        cluster_set = song_to_cluster_set.get(song, set())

        output_vector = [1 if other_song in cluster_set else 0 for other_song in songs_sorted]
        favorites_vector = [1 if i == idx else 0 for i in range(len(songs_sorted))]

        entry = {
            "input": song,
            "output": output_vector,
            "favorites": favorites_vector
        }
        
        # Write one object per line
        json.dump(entry, f, separators=(',', ':'))
        
        if idx != len(songs_sorted) - 1:
            f.write(',\n')  # Comma after every object except the last
        else:
            f.write('\n')
    f.write(']')

