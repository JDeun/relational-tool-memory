"""English requests for eight operations, two direct then two indirect."""

EN = (
    (
        "Can you pad this reference number with leading zeros?",
        "Add zeros on the left to fit this order ID into its fixed-width field.",
        "The ticket printer needs a digit in every slot. How should this short ticket number look?",
        "The spreadsheet dropped the zeros at the front of my booking code. Can you put them back?",
    ),
    (
        "Calculate the average speed for this trip from the speeds on each leg.",
        "Could you combine these section speeds into one overall travel speed?",
        "The van kept a different pace on each stretch. What goes in the trip summary under average speed?",
        "What single cruising speed would give the cyclist the same total travel time over the route?",
    ),
    (
        "Sample these sensor readings at a regular interval.",
        "Can you take evenly spaced observations from this sequence of measurements?",
        "The temperature log is too dense for the display. Which readings survive the regular skips?",
        "Our preview jumps forward a fixed number of frames each time. Can you show me the frames it lands on?",
    ),
    (
        "Convert this decimal reading to a fraction.",
        "Can you express this decimal value as a ratio of two integers?",
        "The scale gives me a decimal, but the form has boxes for a numerator and a denominator. What goes in them?",
        "I need to mark this decimal measurement on a drawing. How would it look with one number above a fraction bar and one below?",
    ),
    (
        "What's the straight-line distance between these two survey points?",
        "Can you calculate the distance from the origin to this coordinate?",
        "The two markers are on opposite sides of the site. How far apart are they as the crow flies?",
        "If we went straight from the launch point to the beacon, how far would we travel?",
    ),
    (
        "Split this text into individual lines.",
        "Can you make a list of the lines in this log?",
        "I'm loading this poem into an editor that expects one entry per line. Can you prepare it?",
        "What would the items in the preview look like if each line of the pasted notes got its own box?",
    ),
    (
        "Find the calendar week that contains this invoice date.",
        "Which numbered week does the dispatch date fall in?",
        "Warehouse folders are labeled by week. Which folder should receive the packing slip for this date?",
        "We're sorting race results into weekly batches. What week label should go on this event?",
    ),
    (
        "Keep the opening run of amounts that meet our cutoff.",
        "Read the amounts in order and stop at the first one that fails the minimum balance rule.",
        "The cashier checks entries from the top until one falls short. Which amounts make it through before that happens?",
        "The first payment below the limit closes the batch. Which payments from the start of the queue go into it?",
    ),
)
