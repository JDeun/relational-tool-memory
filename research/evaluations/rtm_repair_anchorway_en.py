"""English evaluation requests, with two direct and two indirect forms per task."""

EN = (
    (
        "Can you rank the words in this passage by frequency?",
        "Which words occur most often in these notes, and how often do they appear?",
        "What would the leaderboard for repeated words in this speech look like?",
        "Could you show which terms dominate the transcript based on how often they're used?",
    ),
    (
        "Can you format this duration for the timer display?",
        "How should this elapsed time appear in the activity log?",
        "What would the stopwatch read at the end of this run?",
        "How would the player show the length of this recording?",
    ),
    (
        "Could you write these fields as a comma-separated row?",
        "Can you turn this spreadsheet row into a line of comma-delimited text?",
        "What would this entry look like in the export file that uses commas between columns?",
        "How should I put these values on one line for an importer that splits fields at commas?",
    ),
    (
        "What is the standard deviation of these measurements?",
        "Can you calculate the standard deviation for this set of scores?",
        "What figure goes in the column marked SD next to the average reading?",
        "Could you take the square root of the variance for these readings?",
    ),
    (
        "Can you indent the lines in this text block?",
        "Could you add the requested indentation to this passage?",
        "How would this excerpt look set in from the left margin as a block quote?",
        "Can you shift this whole passage to the right for the nested section?",
    ),
    (
        "Can you escape the markup characters in this text for a web page?",
        "Could you encode the special characters in this snippet so it displays as plain text?",
        "How can I put this example on the page so the browser shows the tags literally?",
        "What should I paste into the page source to make these angle brackets visible to readers?",
    ),
    (
        "Can you sort these records by the numeric field?",
        "Could you put the rows in order using the values in the score column?",
        "How would the entries line up if their price tags determined the order?",
        "Can you arrange the property listings according to their floor area?",
    ),
    (
        "Can you normalize the accented characters in this text?",
        "Could you standardize how the accent marks in these names are stored?",
        "These accented names look alike but fail to match. Can you align their underlying text?",
        "How can I give these accented words a consistent underlying form without changing how they look?",
    ),
)
