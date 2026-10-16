'use strict';
// Albanian dates for the site: "e premte, 16 tetor 1981". Computed in UTC so the weekday
// of an ISO date never shifts with the reader's time zone.
(function () {
  const MONTHS = ['janar', 'shkurt', 'mars', 'prill', 'maj', 'qershor', 'korrik', 'gusht',
    'shtator', 'tetor', 'nëntor', 'dhjetor'];
  const WEEKDAYS = ['e diel', 'e hënë', 'e martë', 'e mërkurë', 'e enjte', 'e premte', 'e shtunë'];

  window.albanianDay = (month, day) => `${day} ${MONTHS[month - 1]}`;

  window.albanianDate = (iso, weekday = true) => {
    const [y, m, d] = iso.split('-').map(Number);
    const short = `${window.albanianDay(m, d)} ${y}`;
    return weekday ? `${WEEKDAYS[new Date(Date.UTC(y, m - 1, d)).getUTCDay()]}, ${short}` : short;
  };
})();
