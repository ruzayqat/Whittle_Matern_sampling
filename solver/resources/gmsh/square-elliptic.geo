// parameters

// box size
box_size = 1.0;

// ellipse center
elliptic_center_x = 0.55;
elliptic_center_y = 0.55;

// ellipse major and minor size
elliptic_major_radius = 0.15;
elliptic_minor_radius = 0.1;

// ellipse rotation angle (between 0 and Pi/2)
elliptic_rotation_angle = Pi/8;

// The following variables will be used to define the subdivision
major_change_x = elliptic_major_radius * Cos(elliptic_rotation_angle);
major_change_y = elliptic_major_radius * Sin(elliptic_rotation_angle);

minor_change_x = elliptic_minor_radius * Cos(elliptic_rotation_angle);
minor_change_y = elliptic_minor_radius * Sin(elliptic_rotation_angle);

// box points
Point(1) = {0, 0, 0};
Point(2) = {box_size, 0, 0};
Point(3) = {box_size, box_size, 0};
Point(4) = {0, box_size, 0};

// elliptic
Point(5) = {elliptic_center_x, elliptic_center_y, 0}; // center
Point(6) = {elliptic_center_x + elliptic_major_radius, elliptic_center_y, 0}; // right
Point(7) = {elliptic_center_x, elliptic_center_y + elliptic_minor_radius, 0}; // top
Point(8) = {elliptic_center_x - elliptic_major_radius, elliptic_center_y, 0}; // left
Point(9) = {elliptic_center_x, elliptic_center_y - elliptic_minor_radius, 0}; // bottom

Ellipse(1) = {6, 5, 7, 7};
Ellipse(2) = {7, 5, 8, 8};
Ellipse(3) = {8, 5, 9, 9};
Ellipse(4) = {9, 5, 6, 6};

// Now we rotate the ellipse by the angle @p elliptic_rotation_angle.
// Note that Point 6 to 9 will accordingly changed.
Rotate {{0, 0, 1}, {elliptic_center_x, elliptic_center_y, 0}, elliptic_rotation_angle} {
    Curve{1, 2, 3, 4}; 
  }

// We next project the Point 6-8 onto the box boundaries so that we can gmsh surfaces
// with (curved) quads for meshing. 
//Point(10) = (elliptic_center_x - major_change_x, 0, 0);
//Point(11) = (elliptic_center_x + minor_change_y, 0, 0);
//Point(12) = (1, elliptic_center_y - minor_change_x, 0);
//Point(13) = (1, elliptic_center_y + major_change_y, 0);
//Point(14) = (elliptic_center_x + major_change_x, 1, 0);
//Point(15) = (elliptic_center_x - minor_change_y, 1, 0);
//Point(16) = (0, elliptic_center_y + minor_change_x, 0);
//Point(17) = (0, elliptic_center_y - major_change_y, 0);

Line(5) = {1,2};
Line(6) = {2,3};
Line(7) = {3,4};
Line(8) = {4,1};

// Define lines that will be used for the (curved) quads.
//Line(5) = {1, 10};
//Line(6) = {10, 11};
//Line(7) = {11, 2};
//Line(8) = {2, 12};
//Line(9) = {12, 13};
//Line(10) = {13, 3};
//Line(11) = {3, 14};
//Line(12) = {14, 15};
//Line(13) = {15, 4};
//Line(14) = {4, 16};
//Line(15) = {16, 17};
//Line(16) = {17, 1};

//Line(17) = {10, 8};
//Line(18) = {11, 9};
//Line(19) = {12, 9};
//Line(20) = {13, 6};
//Line(21) = {14, 6};
//Line(22) = {15, 7};
//Line(23) = {16, 7};
//Line(24) = {17, 8};

// Define quads
Curve Loop(1) = {5, 6, 7, 8};

//Curve Loop(1) = {3, 4, 1, 2};
//Curve Loop(2) = {16, 5, 17, -24};
//Curve Loop(3) = {6, 18, -3, -17};
//Curve Loop(4) = {7, 8, 19, -18};
//Curve Loop(5) = {9, 20, -4, -19};
//Curve Loop(6) = {10, 11, 21, -20};
//Curve Loop(7) = {12, 22, -1, -21};
//Curve Loop(8) = {13, 14, 23, -22};
//Curve Loop(9) = {15, 24, -2, -23};

Surface(1) = {1};
//Surface(2) = {2};
//Surface(3) = {3};
//Surface(4) = {4};
//Surface(5) = {5};
//Surface(6) = {6};
//Surface(7) = {7};
//Surface(8) = {8};
//Surface(9) = {9};

Curve{1,2,3,4} In Surface {1};

// Assign the material ids for ecah quad. Here the ellipse has the material id 1.
Physical Surface(1) = {1};
// Physical Surface(2) = {2, 3, 4, 5, 6, 7, 8, 9};

// Mesh options (https://gmsh.info/doc/texinfo/gmsh.html#Mesh-options) for more info. 
Mesh.Algorithm = 6; // quasi-Structure Quad (experiment)
Mesh.RecombinationAlgorithm = 0; // simple
Mesh.SubdivisionAlgorithm = 2; // all hexahedra
Mesh.Smoothing = 1; // Number of smoothing steps applied to the final mesh.
Mesh.MeshSizeMin = 0.3; // minimal of the cell size
Mesh.MeshSizeMax = 0.4; // maximal of the mesh cell size
Mesh.MeshSizeFactor = 1.0;
Show "*";